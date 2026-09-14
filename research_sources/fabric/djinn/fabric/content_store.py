"""Bounded immutable content storage and atomic manifest publication for CPU mocks."""

from __future__ import annotations

import hashlib
import threading
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from .model_manifest import ModelManifest, ModelManifestRegistry


class ContentVerificationError(ValueError):
    """Supplied component bytes do not match the canonical manifest declaration."""


class ContentAdmissionError(RuntimeError):
    """A verified publication would exceed immutable object-store capacity."""


@dataclass(frozen=True)
class ContentStorePolicy:
    max_objects: int = 8192
    max_content_bytes: int = 64 * 1024 * 1024
    max_chunks_per_object: int = 1_000_000

    def __post_init__(self) -> None:
        _require_positive(self.max_objects, "max_objects")
        _require_positive(self.max_content_bytes, "max_content_bytes")
        _require_positive(self.max_chunks_per_object, "max_chunks_per_object")


@dataclass(frozen=True)
class PublicationResult:
    manifest_digest: str
    replayed: bool
    new_objects: int
    new_bytes: int
    reused_objects: int


class ImmutableContentStore:
    """Process-local immutable object store with failure-atomic manifest commits.

    Sources are keyed by component content digest and yield immutable ``bytes`` chunks. A source is
    required for every object not already retained. Sources for retained objects are optional, but
    when supplied they are fully reverified instead of silently ignored.
    """

    def __init__(
        self,
        policy: Optional[ContentStorePolicy] = None,
        manifest_registry: Optional[ModelManifestRegistry] = None,
    ):
        self.policy = policy if policy is not None else ContentStorePolicy()
        if not isinstance(self.policy, ContentStorePolicy):
            raise TypeError("policy must be a ContentStorePolicy")
        self.manifest_registry = (
            manifest_registry
            if manifest_registry is not None
            else ModelManifestRegistry()
        )
        if not isinstance(self.manifest_registry, ModelManifestRegistry):
            raise TypeError("manifest_registry must be a ModelManifestRegistry")
        self._lock = threading.RLock()
        self._objects: Dict[str, bytes] = {}
        self._manifest_objects: Dict[str, Tuple[str, ...]] = {}
        self._object_refcounts: Counter = Counter()
        self._content_bytes = 0
        self._totals: Counter = Counter()
        self.manifest_registry._bind_content_store(self)

    def publish_manifest(
        self,
        manifest: ModelManifest,
        sources: Mapping[str, Iterable[bytes]],
    ) -> PublicationResult:
        """Verify component streams and atomically make the manifest registerable."""

        if not isinstance(manifest, ModelManifest):
            raise TypeError("manifest must be a ModelManifest")
        if not isinstance(sources, Mapping):
            raise TypeError("sources must be a digest-to-chunk-iterable mapping")
        manifest_digest = manifest.digest()
        expected_sizes = self._expected_sizes(manifest)
        expected_digests = set(expected_sizes)
        supplied_digests = set(sources)
        if not all(isinstance(digest, str) for digest in supplied_digests):
            raise ContentVerificationError("every source key must be a digest string")
        unknown_sources = supplied_digests - expected_digests
        if unknown_sources:
            raise ContentVerificationError(
                "sources contain digests absent from manifest: %s"
                % sorted(unknown_sources)
            )

        with self._lock:
            if manifest_digest in self._manifest_objects:
                self._totals["publication_replays"] += 1
                object_count = len(self._manifest_objects[manifest_digest])
                return PublicationResult(
                    manifest_digest,
                    replayed=True,
                    new_objects=0,
                    new_bytes=0,
                    reused_objects=object_count,
                )
            missing_digests = {
                digest for digest in expected_digests if digest not in self._objects
            }
            missing_sources = {
                digest
                for digest in missing_digests
                if digest not in supplied_digests
            }
            expected_new_bytes = sum(expected_sizes[digest] for digest in missing_digests)
            if len(self._objects) + len(missing_digests) > self.policy.max_objects:
                self._totals["object_capacity_rejections"] += 1
                raise ContentAdmissionError(
                    "immutable object count capacity is exhausted"
                )
            if self._content_bytes + expected_new_bytes > self.policy.max_content_bytes:
                self._totals["byte_capacity_rejections"] += 1
                raise ContentAdmissionError(
                    "immutable content byte capacity is exhausted"
                )
        if missing_sources:
            raise ContentVerificationError(
                "manifest components have no retained object or source: %s"
                % sorted(missing_sources)
            )

        verified: Dict[str, bytes] = {}
        for digest in sorted(supplied_digests):
            verified[digest] = self._verify_source(
                digest, expected_sizes[digest], sources[digest]
            )

        with self._lock:
            if manifest_digest in self._manifest_objects:
                self._totals["publication_replays"] += 1
                object_count = len(self._manifest_objects[manifest_digest])
                return PublicationResult(
                    manifest_digest,
                    replayed=True,
                    new_objects=0,
                    new_bytes=0,
                    reused_objects=object_count,
                )

            for digest, expected_size in expected_sizes.items():
                retained = self._objects.get(digest)
                if retained is None:
                    if digest not in verified:
                        raise ContentVerificationError(
                            "concurrent publication did not retain required object %s"
                            % digest
                        )
                elif len(retained) != expected_size:
                    raise RuntimeError(
                        "retained immutable object size contradicts manifest"
                    )
                if retained is not None and digest in verified and retained != verified[digest]:
                    raise RuntimeError(
                        "SHA-256 collision between retained and supplied immutable objects"
                    )

            new_digests = sorted(
                digest for digest in expected_digests if digest not in self._objects
            )
            new_bytes = sum(len(verified[digest]) for digest in new_digests)
            if len(self._objects) + len(new_digests) > self.policy.max_objects:
                self._totals["object_capacity_rejections"] += 1
                raise ContentAdmissionError("immutable object count capacity is exhausted")
            if self._content_bytes + new_bytes > self.policy.max_content_bytes:
                self._totals["byte_capacity_rejections"] += 1
                raise ContentAdmissionError("immutable content byte capacity is exhausted")

            object_digests = tuple(sorted(expected_digests))
            inserted: List[str] = []
            referenced: List[str] = []
            try:
                for digest in new_digests:
                    content = verified[digest]
                    self._objects[digest] = content
                    self._content_bytes += len(content)
                    inserted.append(digest)
                self._manifest_objects[manifest_digest] = object_digests
                for digest in object_digests:
                    self._object_refcounts[digest] += 1
                    referenced.append(digest)
                self.manifest_registry._publish_content_verified(manifest, self)
            except Exception:
                self._manifest_objects.pop(manifest_digest, None)
                for digest in referenced:
                    self._object_refcounts[digest] -= 1
                    if self._object_refcounts[digest] == 0:
                        del self._object_refcounts[digest]
                for digest in inserted:
                    content = self._objects.pop(digest)
                    self._content_bytes -= len(content)
                self._totals["transaction_rollbacks"] += 1
                raise

            self._totals["manifests_committed"] += 1
            self._totals["objects_inserted"] += len(new_digests)
            self._totals["bytes_inserted"] += new_bytes
            return PublicationResult(
                manifest_digest,
                replayed=False,
                new_objects=len(new_digests),
                new_bytes=new_bytes,
                reused_objects=len(object_digests) - len(new_digests),
            )

    def get(self, digest: str) -> bytes:
        """Return one immutable byte string; callers cannot mutate retained storage."""

        with self._lock:
            return self._objects[digest]

    def snapshot(self, verify_hashes: bool = False) -> Dict[str, Any]:
        """Return accounting after checking exact references and optional stored hashes."""

        if not isinstance(verify_hashes, bool):
            raise TypeError("verify_hashes must be a boolean")
        with self._lock:
            self._assert_invariants(verify_hashes)
            return {
                "object_count": len(self._objects),
                "content_bytes": self._content_bytes,
                "manifest_count": len(self._manifest_objects),
                "object_digests": sorted(self._objects),
                "manifest_digests": sorted(self._manifest_objects),
                "object_refcounts": dict(sorted(self._object_refcounts.items())),
                "totals": dict(sorted(self._totals.items())),
                "limits": asdict(self.policy),
            }

    @staticmethod
    def _expected_sizes(manifest: ModelManifest) -> Dict[str, int]:
        expected: Dict[str, int] = {}
        for component in manifest.components:
            prior = expected.get(component.content_digest)
            if prior is not None and prior != component.size_bytes:
                raise ContentVerificationError(
                    "one content digest has conflicting declared sizes"
                )
            expected[component.content_digest] = component.size_bytes
        return expected

    def _verify_source(
        self, expected_digest: str, expected_size: int, source: Iterable[bytes]
    ) -> bytes:
        if isinstance(source, (bytes, bytearray, memoryview, str)):
            raise ContentVerificationError(
                "component source must yield bytes chunks, not be one scalar buffer"
            )
        try:
            iterator = iter(source)
        except TypeError as exc:
            raise ContentVerificationError("component source is not iterable: %s" % exc)
        digest = hashlib.sha256()
        staged = bytearray()
        chunk_count = 0
        try:
            for chunk in iterator:
                chunk_count += 1
                if chunk_count > self.policy.max_chunks_per_object:
                    raise ContentVerificationError(
                        "component source exceeds chunk-count limit"
                    )
                if not isinstance(chunk, bytes):
                    raise ContentVerificationError(
                        "component source chunks must be immutable bytes"
                    )
                if not chunk:
                    raise ContentVerificationError(
                        "empty chunks are forbidden; use an empty iterable for empty content"
                    )
                if len(staged) + len(chunk) > expected_size:
                    raise ContentVerificationError(
                        "component source exceeds declared size"
                    )
                staged.extend(chunk)
                digest.update(chunk)
        except ContentVerificationError:
            raise
        except Exception as exc:
            raise ContentVerificationError("component source failed during iteration: %s" % exc)
        if len(staged) != expected_size:
            raise ContentVerificationError(
                "component source size %d does not match declared size %d"
                % (len(staged), expected_size)
            )
        actual_digest = "sha256:" + digest.hexdigest()
        if actual_digest != expected_digest:
            raise ContentVerificationError(
                "component source digest does not match manifest"
            )
        return bytes(staged)

    def _assert_invariants(self, verify_hashes: bool) -> None:
        if len(self._objects) > self.policy.max_objects:
            raise RuntimeError("immutable object count exceeds configured capacity")
        if self._content_bytes != sum(len(value) for value in self._objects.values()):
            raise RuntimeError("immutable content byte accounting is inconsistent")
        if self._content_bytes > self.policy.max_content_bytes:
            raise RuntimeError("immutable content bytes exceed configured capacity")
        expected_refcounts: Counter = Counter()
        for manifest_digest, object_digests in self._manifest_objects.items():
            if not self.manifest_registry.contains_verified(manifest_digest):
                raise RuntimeError("committed manifest is not registerable")
            if tuple(sorted(set(object_digests))) != object_digests:
                raise RuntimeError("manifest object references are not unique and sorted")
            for digest in object_digests:
                if digest not in self._objects:
                    raise RuntimeError("manifest references a missing immutable object")
                expected_refcounts[digest] += 1
        if expected_refcounts != self._object_refcounts:
            raise RuntimeError("immutable object reference accounting is inconsistent")
        if set(self._objects) != set(self._object_refcounts):
            raise RuntimeError("unreferenced immutable object was retained")
        if verify_hashes:
            for digest, content in self._objects.items():
                actual = "sha256:" + hashlib.sha256(content).hexdigest()
                if actual != digest:
                    raise RuntimeError("retained immutable object hash is inconsistent")


def _require_positive(value: Any, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError("%s must be a positive integer" % name)
