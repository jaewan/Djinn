"""Authority-owned append-only resident state for Hugging Face KV caches.

The execution representation is deliberately different from a portable
``ContinuationBundle``.  Successful warm steps retain tensors on the worker
device and bind only the newly appended cache slice.  A canonical bundle is
constructed only at an explicit snapshot/park boundary.

This adapter owns bytes, never lifecycle authority.  ``ProcessAuthority`` owns
the adapter instance in its process record and linearizes capabilities,
versions, receipts, publication, adoption, placement, and destruction.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import json
from typing import Any, Mapping, Optional

import torch

from djinn.core.continuation_bundle import (
    ContinuationBundle,
    build_continuation,
    restore_continuation,
    validate_continuation,
)
from djinn.core.transition_registry import TransitionSpec
from djinn.tensor_process.kv_continuation import (
    KVContinuationError,
    KV_SCHEMA,
    KV_TRANSITION_NAME,
    _CACHE_NAME,
    _SEED_NAME,
    _legacy_cache,
    _resolve_model,
    _sequence_length,
    restore_legacy_cache,
)
from djinn.tensor_process.state_engine import (
    CompletionFence,
    FunctionalReplaceStateEngine,
    ResidentAttempt,
    completion_fence_for,
)


class ResidentKVError(KVContinuationError):
    """A request cannot be executed by the append-only resident discipline."""


_RESIDENT_CONTENT_ROOT = "resident_content_root"


def _portable_content_root(
    bundle: ContinuationBundle, metadata: Mapping[str, Any],
) -> str:
    """Restore authenticated incremental lineage, or start at the seed digest."""

    root = metadata.get(_RESIDENT_CONTENT_ROOT)
    if root is None:
        if int(bundle.version) != 0:
            raise ResidentKVError(
                "nonzero-version resident KV images require content-root lineage"
            )
        return bundle.digest
    if type(root) is not str or len(root) != 64:
        raise ResidentKVError("portable resident content root must be SHA-256 hex")
    try:
        bytes.fromhex(root)
    except ValueError as exc:
        raise ResidentKVError(
            "portable resident content root must be SHA-256 hex"
        ) from exc
    return root


def _nbytes(tensor: torch.Tensor) -> int:
    return int(tensor.numel() * tensor.element_size())


def _storage_interval(tensor: torch.Tensor) -> tuple[int, int, int]:
    """Return storage identity and the conservative byte interval of a view."""
    storage = tensor.untyped_storage()
    base = int(storage.data_ptr())
    if tensor.numel() == 0:
        return (base, 0, 0)
    # Cache tensors admitted below are contiguous, so this exact interval is
    # sufficient and avoids pretending CUDA pointers are protocol identity.
    start = int(tensor.storage_offset() * tensor.element_size())
    return (base, start, start + _nbytes(tensor))


def _aliases(left: torch.Tensor, right: torch.Tensor) -> bool:
    lb, ls, le = _storage_interval(left)
    rb, rs, re = _storage_interval(right)
    return lb != 0 and lb == rb and max(ls, rs) < min(le, re)


def _tensor_bytes(tensor: torch.Tensor) -> bytes:
    concrete = tensor.detach().to("cpu").contiguous()
    return memoryview(concrete.view(torch.uint8).numpy()).tobytes()


@dataclass(frozen=True)
class ResidentKVAttempt:
    tensors: dict[str, torch.Tensor]
    tensor_versions: dict[str, int]
    metadata: dict[str, Any]
    outputs: dict[str, Any]
    content_root: str
    appended_bytes: int
    completion_fence: CompletionFence

    @property
    def next_version(self) -> int:
        return int(self.metadata["resident_version"])


class ResidentKVProcessAdapter(FunctionalReplaceStateEngine):
    """One-process, private-result append-only KV execution representation.

    Version one intentionally accepts only dense legacy HF caches, batch one,
    one installed immutable model, and the admitted greedy transition.  Model
    execution may allocate a complete private result (as legacy HF caches do),
    but Djinn performs no full-cache host transfer, hash, or reconstruction on
    the steady path.  Publication is a metadata/pointer swap after all checks
    and CUDA completion.  The previously committed tensors are never mutated.
    """

    name = "resident_append_only_kv/v1"
    # The current HF implementation returns a complete physically private
    # cache.  Its logical mutation is append-only, but its physical transaction
    # discipline is accurately classified as functional replacement.
    discipline = "functional_replace/v1"

    def __init__(
        self, *, capacity_tokens: int,
        device_reservation_bytes: int | None = None,
    ) -> None:
        if type(capacity_tokens) is not int or capacity_tokens <= 0:
            raise ValueError("capacity_tokens must be a positive exact int")
        self.capacity_tokens = capacity_tokens
        if device_reservation_bytes is not None and (
            type(device_reservation_bytes) is not int or device_reservation_bytes <= 0
        ):
            raise ValueError("device_reservation_bytes must be a positive exact int")
        self.device_reservation_bytes = device_reservation_bytes
        self._seeded = False
        self._destroyed = False
        self._session_id = ""
        self._continuation_id = ""
        self._device = torch.device("cpu")
        self._tensors: Optional[dict[str, torch.Tensor]] = None
        self._committed_tensor_versions: dict[str, int] = {}
        self._metadata: Optional[dict[str, Any]] = None
        self._parked_bundle: Optional[ContinuationBundle] = None
        self._content_root = ""
        self._commits = 0
        self._aborts = 0
        self._counters = {
            "appended_d2h_bytes": 0,
            "appended_hash_bytes": 0,
            "steady_full_d2h_bytes": 0,
            "steady_full_h2d_bytes": 0,
            "steady_full_hash_bytes": 0,
            "snapshot_d2h_bytes": 0,
            "snapshot_hash_bytes": 0,
            "restore_h2d_bytes": 0,
        }
        self._functional_replace_init()

    @property
    def creation_identity(self) -> str:
        """Content-independent process configuration bound into create replay."""
        return (
            f"{self.name}:discipline={self.discipline}:"
            f"capacity_tokens={self.capacity_tokens}:"
            f"device_reservation_bytes={self.device_reservation_bytes}"
        )

    def seed(self, bundle: ContinuationBundle, *, device: torch.device) -> None:
        if self._seeded or self._destroyed:
            raise ResidentKVError("resident adapter instances are single-use")
        validate_continuation(bundle)
        tensors, metadata = restore_continuation(bundle, device=device)
        self._validate_state(tensors, metadata)
        length = int(metadata["sequence_length"])
        if length > self.capacity_tokens:
            raise ResidentKVError("seed exceeds resident KV capacity")
        self._session_id = bundle.session_id
        self._continuation_id = bundle.continuation_id
        self._device = torch.device(device)
        self._tensors = dict(tensors)
        self._committed_tensor_versions = {
            name: int(tensor._version) for name, tensor in self._tensors.items()
        }
        self._metadata = dict(metadata)
        self._metadata["resident_version"] = int(bundle.version)
        self._content_root = _portable_content_root(bundle, metadata)
        self._seeded = True

    @property
    def version(self) -> int:
        self._require_live()
        assert self._metadata is not None
        return int(self._metadata.get("resident_version", 0))

    @property
    def logical_length(self) -> int:
        self._require_live()
        assert self._metadata is not None
        return int(self._metadata["sequence_length"])

    @property
    def residency(self) -> str:
        self._require_live()
        return "parked" if self._parked_bundle is not None else "resident"

    def prepare(
        self, *, spec: TransitionSpec, inputs: Mapping[str, Any],
        ingress_certifier: object | None = None,
        artifact_lease: object | None = None,
    ) -> ResidentKVAttempt:
        self._require_resident()
        if spec.name != KV_TRANSITION_NAME:
            raise ResidentKVError("resident KV admits only the bound HF greedy transition")
        assert self._metadata is not None and self._tensors is not None
        if spec.binds.get("kv_schema") != KV_SCHEMA:
            raise ResidentKVError("transition lacks the resident KV schema bind")
        if spec.binds.get("model_key") != self._metadata.get("model_key"):
            raise ResidentKVError("transition model key differs from resident state")
        if spec.binds.get("model_artifact_digest") != self._metadata.get("artifact_digest"):
            raise ResidentKVError("transition artifact differs from resident state")

        input_ids = inputs.get("input_ids")
        emit_digest = inputs.get("emit_logits_digest")
        if not torch.is_tensor(input_ids) or input_ids.dtype != torch.long or input_ids.ndim != 2:
            raise ResidentKVError("input_ids must be a rank-2 int64 tensor")
        if input_ids.numel() == 0 or tuple(input_ids.shape[:1]) != (1,):
            raise ResidentKVError("resident KV admits non-empty unpadded batch one")
        if type(emit_digest) is not bool or set(inputs) - {"input_ids", "emit_logits_digest", "_request_id"}:
            raise ResidentKVError("resident KV inputs violate the closed schema")

        prior_length = int(self._metadata["sequence_length"])
        input_length = int(input_ids.shape[1])
        next_length = prior_length + input_length
        if next_length > self.capacity_tokens:
            raise ResidentKVError(
                f"resident KV capacity {self.capacity_tokens} would be exceeded"
            )
        expected_layers = int(self._metadata["num_layers"])
        past = restore_legacy_cache(self._tensors, expected_layers=expected_layers)
        old_versions = {name: int(tensor._version) for name, tensor in self._tensors.items()}
        entry = _resolve_model(
            str(self._metadata["model_key"]), str(self._metadata["artifact_digest"])
        )
        manifest_digest = spec.binds.get("model_manifest_digest")
        if manifest_digest is not None:
            if artifact_lease is None:
                raise ResidentKVError("artifact-bound transition lacks an execution lease")
            manifest = getattr(artifact_lease, "manifest", None)
            if getattr(manifest, "digest", None) != manifest_digest:
                raise ResidentKVError("artifact execution lease has the wrong manifest")
            if getattr(artifact_lease, "payload", None) is not entry.model:
                raise ResidentKVError("artifact execution lease names the wrong model object")
        device_input = input_ids.to(entry.device)
        kwargs = {
            "input_ids": device_input,
            "attention_mask": torch.ones(
                (1, next_length), dtype=torch.long, device=entry.device,
            ),
            "use_cache": True,
        }
        if past:
            kwargs["past_key_values"] = past
        try:
            with torch.inference_mode():
                output = entry.model(**kwargs)
            legacy = _legacy_cache(output.past_key_values)
            raw = {
                f"kv.layer.{index}.{kind}": tensor.detach()
                for index, pair in enumerate(legacy)
                for kind, tensor in zip(("key", "value"), pair)
            }
            if self.device_reservation_bytes is not None:
                current_bytes = sum(_nbytes(tensor) for tensor in self._tensors.values())
                candidate_bytes = sum(_nbytes(tensor) for tensor in raw.values())
                if current_bytes + candidate_bytes > self.device_reservation_bytes:
                    raise ResidentKVError(
                        "resident KV private attempt exceeds its device reservation"
                    )
            self._validate_append_result(
                raw, old_versions, prior_length, next_length,
            )
            last_logits = output.logits[:, -1, :]
            next_token = int(last_logits.argmax(dim=-1).item())
            logits_digest = ""
            if emit_digest:
                logits_digest = hashlib.sha256(
                    _tensor_bytes(last_logits.to(torch.float32))
                ).hexdigest()
            metadata = {
                "schema": KV_SCHEMA,
                "model_key": self._metadata["model_key"],
                "artifact_digest": self._metadata["artifact_digest"],
                "num_layers": len(legacy),
                "sequence_length": next_length,
                "batch_size": 1,
                "steps": int(self._metadata.get("steps", 0)) + 1,
                "resident_version": self.version + 1,
            }
            root, appended_bytes = self._bind_append(
                spec=spec, tensors=raw, prior_length=prior_length,
                next_length=next_length, metadata=metadata,
            )
            return ResidentKVAttempt(
                raw,
                {name: int(tensor._version) for name, tensor in raw.items()},
                metadata,
                {
                    "next_token": next_token,
                    "sequence_length": next_length,
                    "logits_digest": logits_digest,
                },
                root, appended_bytes, completion_fence_for(entry.device),
            )
        except BaseException:
            self._aborts += 1
            raise

    def _committed_tensors(self) -> Mapping[str, torch.Tensor]:
        self._require_resident()
        assert self._tensors is not None
        return dict(self._tensors)

    def _committed_versions(self) -> Mapping[str, int]:
        return dict(self._committed_tensor_versions)

    def _install_private_attempt(self, attempt: ResidentAttempt) -> None:
        """Exception-free publication after preparation and epoch fencing."""
        assert isinstance(attempt, ResidentKVAttempt)
        self._tensors = attempt.tensors
        self._committed_tensor_versions = attempt.tensor_versions
        self._metadata = attempt.metadata
        self._content_root = attempt.content_root
        self._commits += 1
        self._counters["appended_d2h_bytes"] += attempt.appended_bytes
        self._counters["appended_hash_bytes"] += attempt.appended_bytes

    def _validate_prepared_attempt(self, attempt: ResidentAttempt) -> None:
        if not isinstance(attempt, ResidentKVAttempt):
            raise TypeError("attempt must be ResidentKVAttempt")
        if attempt.tensor_versions != {
            name: int(tensor._version) for name, tensor in attempt.tensors.items()
        }:
            raise ResidentKVError("prepared KV tensor versions changed")

    def _discard_private_attempt(
        self, attempt: Optional[ResidentAttempt] = None,
    ) -> None:
        del attempt
        self._aborts += 1

    def snapshot(self) -> ContinuationBundle:
        self._require_live()
        if self._parked_bundle is not None:
            # Bundle payload is immutable bytes, but its canonical entry tables
            # contain dictionaries. Never expose the authoritative parked
            # manifest by reference to an inspecting client.
            return copy.deepcopy(self._parked_bundle)
        assert self._tensors is not None and self._metadata is not None
        self._require_committed_unchanged()
        nbytes = sum(_nbytes(tensor) for tensor in self._tensors.values())
        bundle = build_continuation(
            session_id=self._session_id,
            continuation_id=self._continuation_id,
            tensors=self._tensors,
            metadata={
                **{
                    key: value for key, value in self._metadata.items()
                    if key not in {"resident_version", _RESIDENT_CONTENT_ROOT}
                },
                # This value is inside the canonical bundle digest.  It is
                # logical commitment lineage, never a CUDA pointer/page id.
                _RESIDENT_CONTENT_ROOT: self._content_root,
            },
            version=self.version,
            produced_by=self.name,
        )
        self._counters["snapshot_d2h_bytes"] += nbytes
        self._counters["snapshot_hash_bytes"] += nbytes
        return bundle

    def park(self) -> None:
        self._require_live()
        if self._parked_bundle is not None:
            return
        bundle = self.snapshot()
        self._parked_bundle = bundle
        self._tensors = None

    def park_payload_nbytes(self) -> int:
        """Exact tensor-storage bytes the canonical parked image will retain."""
        self._require_live()
        if self._parked_bundle is not None:
            return len(self._parked_bundle.payload)
        assert self._tensors is not None
        seen: set[tuple[str, int, int]] = set()
        total = 0
        for tensor in self._tensors.values():
            storage = tensor.untyped_storage()
            key = (str(tensor.device), int(storage.data_ptr()), int(storage.nbytes()))
            # Zero-byte storages all expose pointer zero but are irrelevant to
            # capacity. Nonzero storage identity is sufficient within a worker.
            if key not in seen:
                seen.add(key)
                total += int(storage.nbytes())
        return total

    def restore(self) -> None:
        self._require_live()
        if self._parked_bundle is None:
            return
        bundle = self._parked_bundle
        tensors, metadata = restore_continuation(bundle, device=self._device)
        metadata = dict(metadata)
        metadata["resident_version"] = bundle.version
        self._validate_state(tensors, metadata)
        self._counters["restore_h2d_bytes"] += sum(
            _nbytes(tensor) for tensor in tensors.values()
        )
        self._tensors = dict(tensors)
        self._committed_tensor_versions = {
            name: int(tensor._version) for name, tensor in self._tensors.items()
        }
        self._metadata = metadata
        self._parked_bundle = None

    def destroy(self) -> None:
        self._tensors = None
        self._committed_tensor_versions = {}
        self._metadata = None
        self._parked_bundle = None
        self._destroyed = True

    def stats(self) -> dict[str, Any]:
        self._require_live()
        resident = (
            sum(_nbytes(tensor) for tensor in self._tensors.values())
            if self._tensors is not None else 0
        )
        parked = len(self._parked_bundle.payload) if self._parked_bundle is not None else 0
        result = dict(self._counters)
        result.update({
            "name": self.name,
            "discipline": self.discipline,
            "capacity_tokens": self.capacity_tokens,
            "logical_length": self.logical_length,
            "content_root": self._content_root,
            "commits": self._commits,
            "aborts": self._aborts,
            "resident_bytes": resident,
            "parked_bytes": parked,
            # v1 uses complete private HF results rather than a page pool. This
            # is explicit so a benchmark cannot report fictional reservation.
            "reserved_bytes": resident,
            "fragmentation_bytes": 0,
            "residency": self.residency,
        })
        return result

    def _bind_append(
        self, *, spec: TransitionSpec, tensors: Mapping[str, torch.Tensor],
        prior_length: int, next_length: int, metadata: Mapping[str, Any],
    ) -> tuple[str, int]:
        digest = hashlib.sha256()
        digest.update(b"djinn/resident-append-only/v1\0")
        digest.update(self._content_root.encode("ascii"))
        digest.update(spec.digest.encode("ascii"))
        digest.update(json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode())
        total = 0
        for name in sorted(tensors):
            tensor = tensors[name]
            appended = tensor[..., prior_length:next_length, :]
            raw = _tensor_bytes(appended)
            total += len(raw)
            digest.update(name.encode("utf-8"))
            digest.update(str(tensor.dtype).encode("ascii"))
            digest.update(json.dumps(list(appended.shape)).encode("ascii"))
            digest.update(hashlib.sha256(raw).digest())
        return digest.hexdigest(), total

    def _validate_state(self, tensors: Mapping[str, torch.Tensor], metadata: Any) -> None:
        if not isinstance(metadata, Mapping) or metadata.get("schema") != KV_SCHEMA:
            raise ResidentKVError("resident seed is not an HF KV continuation")
        layers = int(metadata.get("num_layers", -1))
        cache = restore_legacy_cache(tensors, expected_layers=layers)
        if _sequence_length(cache) != int(metadata.get("sequence_length", -1)):
            raise ResidentKVError("resident seed length disagrees with its cache")
        if layers and int(metadata.get("batch_size", -1)) != 1:
            raise ResidentKVError("resident KV admits batch size one")
        root = metadata.get(_RESIDENT_CONTENT_ROOT)
        if root is not None:
            if type(root) is not str or len(root) != 64:
                raise ResidentKVError("portable resident content root must be SHA-256 hex")
            try:
                bytes.fromhex(root)
            except ValueError as exc:
                raise ResidentKVError(
                    "portable resident content root must be SHA-256 hex"
                ) from exc

    def _validate_append_result(
        self, tensors: Mapping[str, torch.Tensor], old_versions: Mapping[str, int],
        prior_length: int, next_length: int,
    ) -> None:
        assert self._tensors is not None
        if set(tensors) != set(self._tensors) and set(self._tensors) != {_SEED_NAME}:
            raise ResidentKVError("model changed the closed KV tensor namespace")
        if set(self._tensors) == {_SEED_NAME}:
            if not tensors or any(_CACHE_NAME.fullmatch(name) is None for name in tensors):
                raise ResidentKVError("model did not create a dense KV cache")
        for name, old in self._tensors.items():
            if int(old._version) != old_versions[name]:
                raise ResidentKVError("model mutated committed KV storage")
        for name, new in tensors.items():
            if not new.is_contiguous() or new.requires_grad:
                raise ResidentKVError("resident KV results must be contiguous detached tensors")
            if int(new.shape[0]) != 1 or int(new.shape[-2]) != next_length:
                raise ResidentKVError("model returned a non-append KV shape")
            old = self._tensors.get(name)
            if old is not None:
                if (
                    new.dtype != old.dtype
                    or new.device != old.device
                    or new.ndim != old.ndim
                    or tuple(new.shape[:-2]) != tuple(old.shape[:-2])
                    or int(new.shape[-1]) != int(old.shape[-1])
                    or not torch.equal(
                        new[..., :prior_length, :].contiguous().view(torch.uint8),
                        old.contiguous().view(torch.uint8),
                    )
                ):
                    raise ResidentKVError("model changed the committed KV prefix")
            for old in self._tensors.values():
                if old.numel() and _aliases(old, new):
                    raise ResidentKVError("attempt aliases committed storage")

    def _require_live(self) -> None:
        if not self._seeded or self._destroyed:
            raise ResidentKVError("resident KV adapter is not live")

    def _require_resident(self) -> None:
        self._require_live()
        if self._parked_bundle is not None:
            raise ResidentKVError("resident KV process must be restored before execution")
        self._require_committed_unchanged()

    def _require_committed_unchanged(self) -> None:
        assert self._tensors is not None
        current = {name: int(tensor._version) for name, tensor in self._tensors.items()}
        if current != self._committed_tensor_versions:
            raise ResidentKVError("committed KV storage changed outside publication")


__all__ = [
    "ResidentKVAttempt",
    "ResidentKVError",
    "ResidentKVProcessAdapter",
]
