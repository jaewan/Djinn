"""Canonical immutable model identity for the CPU/mock Djinn Fabric boundary.

The manifest names content by cryptographic digest; it never embeds weight bytes or mutable
session values. ``ImmutableContentStore`` owns byte verification and promotes a canonical manifest
to registerable only after a failure-atomic local commit.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple


MANIFEST_SCHEMA = "djinn.model_manifest.v1"
MAX_MANIFEST_BYTES = 1024 * 1024
MAX_COMPONENTS = 4096
MAX_COMPATIBILITY_ITEMS = 1024
MAX_SEMANTIC_NAME_BYTES = 512
MAX_COMPATIBILITY_NAME_BYTES = 256
MAX_DECLARED_CONTENT_BYTES = (1 << 63) - 1
MAX_JSON_INTEGER_CHARS = 32

_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")
_SEMANTIC_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]*$")
_COMPATIBILITY_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:+/-]*$")


class ManifestValidationError(ValueError):
    """Manifest bytes or typed fields violate the canonical v1 contract."""


class ManifestAdmissionError(RuntimeError):
    """The bounded manifest registry cannot retain another distinct manifest."""


class ContentRole(str, Enum):
    ARCHITECTURE = "architecture"
    CONFIGURATION = "configuration"
    WEIGHT = "weight"
    IMMUTABLE_BUFFER = "immutable_buffer"
    ADAPTER = "adapter"
    TOKENIZER = "tokenizer"
    EXECUTION_CODE = "execution_code"


class TokenizerMode(str, Enum):
    NOT_APPLICABLE = "not_applicable"
    EXTERNAL_PRETOKENIZED = "external_pretokenized"
    FABRIC_APPLIED = "fabric_applied"


def sha256_digest(data: bytes) -> str:
    """Return the protocol spelling of SHA-256 over one immutable byte string."""

    if not isinstance(data, bytes):
        raise TypeError("digest input must be bytes")
    return "sha256:" + hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class ModelComponent:
    """One immutable, semantically named model component."""

    role: ContentRole
    semantic_name: str
    content_digest: str
    size_bytes: int

    def __post_init__(self) -> None:
        if not isinstance(self.role, ContentRole):
            raise ManifestValidationError("component role must be a ContentRole")
        _validate_name(
            self.semantic_name,
            "component semantic_name",
            _SEMANTIC_NAME,
            MAX_SEMANTIC_NAME_BYTES,
        )
        if any(segment in {"", ".", ".."} for segment in self.semantic_name.split("/")):
            raise ManifestValidationError("component semantic_name contains an ambiguous path segment")
        _validate_digest(self.content_digest, "component content_digest")
        _validate_size(self.size_bytes, "component size_bytes")

    @classmethod
    def from_bytes(cls, role: ContentRole, semantic_name: str, content: bytes) -> "ModelComponent":
        if not isinstance(content, bytes):
            raise TypeError("component content must be bytes")
        return cls(role, semantic_name, sha256_digest(content), len(content))

    def as_dict(self) -> Dict[str, Any]:
        return {
            "content_digest": self.content_digest,
            "role": self.role.value,
            "semantic_name": self.semantic_name,
            "size_bytes": self.size_bytes,
        }


@dataclass(frozen=True)
class ExecutionCompatibility:
    """Public worker capabilities required to interpret the immutable content."""

    runtime_abi: str
    required_operators: Tuple[str, ...]
    required_features: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _validate_name(
            self.runtime_abi,
            "runtime_abi",
            _COMPATIBILITY_NAME,
            MAX_COMPATIBILITY_NAME_BYTES,
        )
        _validate_name_set(self.required_operators, "required_operators", require_nonempty=True)
        _validate_name_set(self.required_features, "required_features", require_nonempty=False)
        object.__setattr__(self, "required_operators", tuple(sorted(self.required_operators)))
        object.__setattr__(self, "required_features", tuple(sorted(self.required_features)))

    def as_dict(self) -> Dict[str, Any]:
        return {
            "required_features": sorted(self.required_features),
            "required_operators": sorted(self.required_operators),
            "runtime_abi": self.runtime_abi,
        }


@dataclass(frozen=True)
class ModelManifest:
    """Serialization-independent immutable model manifest v1."""

    model_format: str
    components: Tuple[ModelComponent, ...]
    compatibility: ExecutionCompatibility
    tokenizer_mode: TokenizerMode
    mutable_state_schema_digest: str

    def __post_init__(self) -> None:
        _validate_name(
            self.model_format,
            "model_format",
            _COMPATIBILITY_NAME,
            MAX_COMPATIBILITY_NAME_BYTES,
        )
        if not isinstance(self.components, tuple):
            raise ManifestValidationError("components must be an immutable tuple")
        if not self.components or len(self.components) > MAX_COMPONENTS:
            raise ManifestValidationError("component count must be in [1, %d]" % MAX_COMPONENTS)
        if not isinstance(self.compatibility, ExecutionCompatibility):
            raise ManifestValidationError("compatibility must be an ExecutionCompatibility")
        if not isinstance(self.tokenizer_mode, TokenizerMode):
            raise ManifestValidationError("tokenizer_mode must be a TokenizerMode")
        _validate_digest(self.mutable_state_schema_digest, "mutable_state_schema_digest")

        seen = set()
        digest_sizes: Dict[str, int] = {}
        counts: Dict[ContentRole, int] = {role: 0 for role in ContentRole}
        declared_bytes = 0
        for component in self.components:
            if not isinstance(component, ModelComponent):
                raise ManifestValidationError("every component must be a ModelComponent")
            key = (component.role, component.semantic_name)
            if key in seen:
                raise ManifestValidationError(
                    "duplicate component semantic key: %s/%s" % (component.role.value, component.semantic_name)
                )
            seen.add(key)
            prior_size = digest_sizes.get(component.content_digest)
            if prior_size is not None and prior_size != component.size_bytes:
                raise ManifestValidationError(
                    "one component content digest has conflicting declared sizes"
                )
            digest_sizes[component.content_digest] = component.size_bytes
            counts[component.role] += 1
            declared_bytes += component.size_bytes
            if declared_bytes > MAX_DECLARED_CONTENT_BYTES:
                raise ManifestValidationError("total declared content exceeds signed 63-bit limit")
        if counts[ContentRole.ARCHITECTURE] != 1:
            raise ManifestValidationError("manifest requires exactly one architecture component")
        if counts[ContentRole.CONFIGURATION] != 1:
            raise ManifestValidationError("manifest requires exactly one configuration component")
        if counts[ContentRole.WEIGHT] < 1:
            raise ManifestValidationError("manifest requires at least one weight component")
        tokenizer_count = counts[ContentRole.TOKENIZER]
        if self.tokenizer_mode == TokenizerMode.FABRIC_APPLIED and tokenizer_count < 1:
            raise ManifestValidationError("fabric-applied tokenization requires a tokenizer component")
        if self.tokenizer_mode != TokenizerMode.FABRIC_APPLIED and tokenizer_count:
            raise ManifestValidationError("tokenizer components are forbidden unless Fabric applies tokenization")

        object.__setattr__(
            self,
            "components",
            tuple(
                sorted(
                    self.components,
                    key=lambda component: (
                        component.role.value,
                        component.semantic_name,
                    ),
                )
            ),
        )

        if len(self.canonical_bytes()) > MAX_MANIFEST_BYTES:
            raise ManifestValidationError("canonical manifest exceeds %d bytes" % MAX_MANIFEST_BYTES)

    def as_dict(self) -> Dict[str, Any]:
        components = sorted(
            self.components,
            key=lambda component: (component.role.value, component.semantic_name),
        )
        return {
            "compatibility": self.compatibility.as_dict(),
            "components": [component.as_dict() for component in components],
            "model_format": self.model_format,
            "mutable_state_schema_digest": self.mutable_state_schema_digest,
            "schema": MANIFEST_SCHEMA,
            "tokenizer_mode": self.tokenizer_mode.value,
        }

    def canonical_bytes(self) -> bytes:
        return json.dumps(
            self.as_dict(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("ascii")

    def digest(self) -> str:
        return sha256_digest(self.canonical_bytes())

    @classmethod
    def from_canonical_bytes(cls, data: bytes, expected_digest: Optional[str] = None) -> "ModelManifest":
        if not isinstance(data, bytes):
            raise ManifestValidationError("canonical manifest must be bytes")
        if not data or len(data) > MAX_MANIFEST_BYTES:
            raise ManifestValidationError("canonical manifest byte length must be in [1, %d]" % MAX_MANIFEST_BYTES)
        try:
            decoded = data.decode("ascii", errors="strict")
            root = json.loads(
                decoded,
                object_pairs_hook=_object_without_duplicates,
                parse_int=_parse_json_integer,
                parse_constant=_reject_json_constant,
            )
        except (
            UnicodeDecodeError,
            json.JSONDecodeError,
            _DuplicateKey,
            RecursionError,
            ValueError,
        ) as exc:
            raise ManifestValidationError("invalid canonical manifest JSON: %s" % exc)
        manifest = _manifest_from_object(root)
        if manifest.canonical_bytes() != data:
            raise ManifestValidationError("manifest bytes are not canonical v1 encoding")
        if expected_digest is not None:
            _validate_digest(expected_digest, "expected_digest")
            if manifest.digest() != expected_digest:
                raise ManifestValidationError("canonical manifest does not match expected digest")
        return manifest


@dataclass(frozen=True)
class ManifestRegistryPolicy:
    max_manifests: int = 1024
    max_canonical_bytes: int = 64 * 1024 * 1024

    def __post_init__(self) -> None:
        _validate_positive(self.max_manifests, "max_manifests")
        _validate_positive(self.max_canonical_bytes, "max_canonical_bytes")


class ModelManifestRegistry:
    """Thread-safe bounded registry separating canonical metadata from verified content."""

    def __init__(self, policy: Optional[ManifestRegistryPolicy] = None):
        self.policy = policy if policy is not None else ManifestRegistryPolicy()
        if not isinstance(self.policy, ManifestRegistryPolicy):
            raise TypeError("policy must be a ManifestRegistryPolicy")
        self._canonical_by_digest: Dict[str, bytes] = {}
        self._verified_digests: Set[str] = set()
        self._content_store: Optional[Any] = None
        self._canonical_bytes = 0
        self._lock = threading.RLock()

    def publish(self, manifest: ModelManifest) -> str:
        """Publish canonical metadata without claiming component-byte verification."""

        if not isinstance(manifest, ModelManifest):
            raise TypeError("manifest must be a ModelManifest")
        canonical = manifest.canonical_bytes()
        digest = sha256_digest(canonical)
        with self._lock:
            return self._publish_locked(canonical, digest)

    def publish_canonical(self, data: bytes, expected_digest: Optional[str] = None) -> str:
        return self.publish(ModelManifest.from_canonical_bytes(data, expected_digest))

    def contains(self, digest: str) -> bool:
        if not isinstance(digest, str) or not _DIGEST.fullmatch(digest):
            return False
        with self._lock:
            return digest in self._canonical_by_digest

    def contains_verified(self, digest: str) -> bool:
        if not isinstance(digest, str) or not _DIGEST.fullmatch(digest):
            return False
        with self._lock:
            return digest in self._verified_digests

    def _bind_content_store(self, store: Any) -> None:
        with self._lock:
            if self._content_store is not None and self._content_store is not store:
                raise RuntimeError("manifest registry is already bound to a content store")
            self._content_store = store

    def _publish_content_verified(self, manifest: ModelManifest, store: Any) -> str:
        if not isinstance(manifest, ModelManifest):
            raise TypeError("manifest must be a ModelManifest")
        canonical = manifest.canonical_bytes()
        digest = sha256_digest(canonical)
        with self._lock:
            if self._content_store is not store:
                raise RuntimeError("content verification came from an unbound store")
            self._publish_locked(canonical, digest)
            self._verified_digests.add(digest)
            return digest

    def _publish_locked(self, canonical: bytes, digest: str) -> str:
        prior = self._canonical_by_digest.get(digest)
        if prior is not None:
            if prior != canonical:
                raise RuntimeError("SHA-256 collision between canonical manifests")
            return digest
        if len(self._canonical_by_digest) >= self.policy.max_manifests:
            raise ManifestAdmissionError("manifest count capacity is exhausted")
        if self._canonical_bytes + len(canonical) > self.policy.max_canonical_bytes:
            raise ManifestAdmissionError("manifest byte capacity is exhausted")
        self._canonical_by_digest[digest] = canonical
        self._canonical_bytes += len(canonical)
        return digest

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "manifest_count": len(self._canonical_by_digest),
                "canonical_bytes": self._canonical_bytes,
                "verified_manifest_count": len(self._verified_digests),
                "verified_digests": sorted(self._verified_digests),
                "digests": sorted(self._canonical_by_digest),
                "limits": {
                    "max_manifests": self.policy.max_manifests,
                    "max_canonical_bytes": self.policy.max_canonical_bytes,
                },
            }


class _DuplicateKey(ValueError):
    pass


def _object_without_duplicates(pairs: Iterable[Tuple[str, Any]]) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateKey("duplicate JSON key: %s" % key)
        result[key] = value
    return result


def _parse_json_integer(token: str) -> int:
    if len(token) > MAX_JSON_INTEGER_CHARS:
        raise ValueError("JSON integer token is too long")
    return int(token)


def _reject_json_constant(token: str) -> None:
    raise ValueError("non-finite JSON constant is forbidden: %s" % token)


def _manifest_from_object(root: Any) -> ModelManifest:
    _require_object_keys(
        root,
        {
            "compatibility",
            "components",
            "model_format",
            "mutable_state_schema_digest",
            "schema",
            "tokenizer_mode",
        },
        "manifest",
    )
    if root["schema"] != MANIFEST_SCHEMA:
        raise ManifestValidationError("unsupported manifest schema")
    components_obj = root["components"]
    if not isinstance(components_obj, list):
        raise ManifestValidationError("components must be an array")
    if len(components_obj) > MAX_COMPONENTS:
        raise ManifestValidationError("component count exceeds limit")
    components: List[ModelComponent] = []
    for index, item in enumerate(components_obj):
        _require_object_keys(
            item,
            {"content_digest", "role", "semantic_name", "size_bytes"},
            "components[%d]" % index,
        )
        try:
            role = ContentRole(item["role"])
        except (TypeError, ValueError):
            raise ManifestValidationError("components[%d].role is invalid" % index)
        components.append(
            ModelComponent(
                role,
                item["semantic_name"],
                item["content_digest"],
                item["size_bytes"],
            )
        )
    compatibility_obj = root["compatibility"]
    _require_object_keys(
        compatibility_obj,
        {"required_features", "required_operators", "runtime_abi"},
        "compatibility",
    )
    required_operators = _string_tuple(compatibility_obj["required_operators"], "required_operators")
    required_features = _string_tuple(compatibility_obj["required_features"], "required_features")
    try:
        tokenizer_mode = TokenizerMode(root["tokenizer_mode"])
    except (TypeError, ValueError):
        raise ManifestValidationError("tokenizer_mode is invalid")
    return ModelManifest(
        model_format=root["model_format"],
        components=tuple(components),
        compatibility=ExecutionCompatibility(
            runtime_abi=compatibility_obj["runtime_abi"],
            required_operators=required_operators,
            required_features=required_features,
        ),
        tokenizer_mode=tokenizer_mode,
        mutable_state_schema_digest=root["mutable_state_schema_digest"],
    )


def _require_object_keys(value: Any, expected: set, path: str) -> None:
    if not isinstance(value, dict):
        raise ManifestValidationError("%s must be an object" % path)
    actual = set(value)
    if actual != expected:
        raise ManifestValidationError(
            "%s keys differ; missing=%s unknown=%s" % (path, sorted(expected - actual), sorted(actual - expected))
        )


def _string_tuple(value: Any, path: str) -> Tuple[str, ...]:
    if not isinstance(value, list):
        raise ManifestValidationError("%s must be an array" % path)
    return tuple(value)


def _validate_digest(value: Any, path: str) -> None:
    if not isinstance(value, str) or not _DIGEST.fullmatch(value):
        raise ManifestValidationError("%s must be sha256:<64 lowercase hex digits>" % path)


def _validate_name(value: Any, path: str, pattern: "re.Pattern[str]", maximum_bytes: int) -> None:
    if not isinstance(value, str) or not pattern.fullmatch(value):
        raise ManifestValidationError("%s has invalid characters or is empty" % path)
    if len(value.encode("ascii")) > maximum_bytes:
        raise ManifestValidationError("%s exceeds %d bytes" % (path, maximum_bytes))


def _validate_name_set(values: Any, path: str, require_nonempty: bool) -> None:
    if not isinstance(values, tuple):
        raise ManifestValidationError("%s must be an immutable tuple" % path)
    if (require_nonempty and not values) or len(values) > MAX_COMPATIBILITY_ITEMS:
        lower = 1 if require_nonempty else 0
        raise ManifestValidationError("%s item count must be in [%d, %d]" % (path, lower, MAX_COMPATIBILITY_ITEMS))
    if len(set(values)) != len(values):
        raise ManifestValidationError("%s contains a duplicate" % path)
    for value in values:
        _validate_name(
            value,
            "%s item" % path,
            _COMPATIBILITY_NAME,
            MAX_COMPATIBILITY_NAME_BYTES,
        )


def _validate_size(value: Any, path: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value > MAX_DECLARED_CONTENT_BYTES:
        raise ManifestValidationError("%s must be an integer in [0, %d]" % (path, MAX_DECLARED_CONTENT_BYTES))


def _validate_positive(value: Any, path: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError("%s must be a positive integer" % path)
