"""Content-addressed registry for typed continuation transitions.

DDR-1 step 2, **revised after audit**. A transition is addressed by a digest
*derived from the deployed artifact*, never by a caller assertion and never by a
mutable name.

Why this was rewritten
----------------------
The first version hashed caller-supplied ``source`` bytes, falling back to
``inspect.getsource``. Both are assertions about content rather than the content
itself, and the audit reproduced two collisions:

* two different callables registered under identical claimed ``source`` bytes
  received the same digest, and the second registration **silently returned the
  first implementation** — so a caller who registered ``b`` would execute ``a``.
  That is the model-cache aliasing failure reproduced inside the registry built
  to prevent it;
* ``inspect.getsource`` returns identical text for every closure produced by one
  factory, so ``make(2)`` and ``make(3)`` collided with no caller override at
  all.

Registered schemas were also mutable after hashing: a nested descriptor could be
changed from ``int`` to ``str`` under an unchanged digest.

What identity is now derived from
---------------------------------
Nothing the caller asserts. The digest covers:

* the **code object** of the implementation, marshalled — so editing or
  monkeypatching the function changes its identity;
* the **defining module file's bytes** and the function's qualified name — so
  the deployed artifact, not a claim about it, is the provenance;
* the **declared dependency manifest**, each resolved to a distribution version
  and a hash of its ``RECORD`` *contents*;
* the **declared external bindings** (for example a model fingerprint), for
  transitions whose behaviour depends on registered immutable content;
* the frozen input/output schemas and the schema version.

A caller may still pass ``expected_digest``, but it is **verified and never
trusted as content**: a mismatch is refused rather than adopted.

Residual risk, stated rather than hidden: a transition whose behaviour depends
on mutable module globals that are not declared in ``binds`` is not fully
captured. Declaring such a dependency is the caller's obligation and the
registry cannot detect the omission.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import marshal
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Mapping, Optional, Sequence

import torch

from djinn.core.owned_artifact import clone_owned_artifact

from .dtype_registry import tensor_to_bytes

TRANSITION_SCHEMA_VERSION = 2

# Closed schema type language (DDR §8.6).
_SCALAR_KINDS = {"tensor", "int", "float", "bool", "str", "bytes"}

MAX_TRANSITION_INPUTS = 256
MAX_SCHEMA_DEPTH = 16


class TransitionRegistryError(ValueError):
    """Base class for registry and admission refusals."""


class TransitionNotRegistered(TransitionRegistryError):
    """The requested transition digest is not registered."""


class TransitionIdentityConflict(TransitionRegistryError):
    """A digest was offered content it does not address."""


class UnidentifiableTransition(TransitionRegistryError):
    """The implementation cannot be bound to a deployed artifact."""


class UnsupportedTransition(TransitionRegistryError):
    """The transition declares something this contract does not carry."""


class TransitionSchemaError(TransitionRegistryError):
    """A request did not match the declared schema."""


# --------------------------------------------------------------- schemas


def _validate_descriptor(descriptor: Any, path: str, depth: int = 0) -> None:
    if depth > MAX_SCHEMA_DEPTH:
        raise TransitionSchemaError(f"schema nests deeper than {MAX_SCHEMA_DEPTH} at {path}")
    if isinstance(descriptor, str):
        if descriptor not in _SCALAR_KINDS:
            raise TransitionSchemaError(f"unknown type {descriptor!r} at {path}")
        return
    if not isinstance(descriptor, Mapping) or "kind" not in descriptor:
        raise TransitionSchemaError(f"malformed type descriptor at {path}")
    kind = descriptor["kind"]
    if kind == "list":
        if "of" not in descriptor:
            raise TransitionSchemaError(f"list descriptor at {path} has no element type")
        _validate_descriptor(descriptor["of"], f"{path}[]", depth + 1)
        return
    if kind == "record":
        fields = descriptor.get("fields")
        if not isinstance(fields, Mapping):
            raise TransitionSchemaError(f"record descriptor at {path} has no fields")
        for name in sorted(fields):
            if not isinstance(name, str):
                raise TransitionSchemaError(f"record field names must be strings at {path}")
            _validate_descriptor(fields[name], f"{path}.{name}", depth + 1)
        return
    if kind in _SCALAR_KINDS:
        return
    raise TransitionSchemaError(f"unknown descriptor kind {kind!r} at {path}")


def _plain_schema(schema: Any, *, label: str) -> dict:
    """Validate and copy a schema into plain, canonical-JSON-safe containers."""
    if not isinstance(schema, Mapping):
        raise TransitionSchemaError(f"{label} schema must be a mapping")
    if len(schema) > MAX_TRANSITION_INPUTS:
        raise TransitionSchemaError(f"{label} schema exceeds the field limit")

    def copy(value: Any) -> Any:
        if isinstance(value, Mapping):
            return {str(k): copy(value[k]) for k in sorted(value, key=str)}
        if isinstance(value, (list, tuple)):
            return [copy(item) for item in value]
        return value

    normalized: dict[str, Any] = {}
    for name in sorted(schema):
        if not isinstance(name, str) or not name:
            raise TransitionSchemaError(f"{label} schema has an invalid field name")
        _validate_descriptor(schema[name], f"{label}.{name}")
        normalized[name] = copy(schema[name])
    return normalized


def _freeze(value: Any) -> Any:
    """Deep-freeze so a registered schema cannot be mutated after hashing."""
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


def validate_schema(schema: Any, *, label: str) -> dict:
    """Public helper: validate a schema and return a plain normalized copy."""
    return _plain_schema(schema, label=label)


def _check_value(value: Any, descriptor: Any, path: str) -> None:
    kind = descriptor if isinstance(descriptor, str) else descriptor["kind"]
    if kind == "tensor":
        if not torch.is_tensor(value):
            raise TransitionSchemaError(f"{path} must be a tensor")
        return
    if kind == "bool":
        if not isinstance(value, bool):
            raise TransitionSchemaError(f"{path} must be a bool")
        return
    if kind == "int":
        if isinstance(value, bool) or not isinstance(value, int):
            raise TransitionSchemaError(f"{path} must be an int")
        return
    if kind == "float":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TransitionSchemaError(f"{path} must be a float")
        return
    if kind == "str":
        if not isinstance(value, str):
            raise TransitionSchemaError(f"{path} must be a str")
        return
    if kind == "bytes":
        if not isinstance(value, (bytes, bytearray)):
            raise TransitionSchemaError(f"{path} must be bytes")
        return
    if kind == "list":
        if not isinstance(value, (list, tuple)):
            raise TransitionSchemaError(f"{path} must be a list")
        for index, item in enumerate(value):
            _check_value(item, descriptor["of"], f"{path}[{index}]")
        return
    if kind == "record":
        if not isinstance(value, Mapping):
            raise TransitionSchemaError(f"{path} must be a record")
        fields = descriptor["fields"]
        missing = set(fields) - set(value)
        extra = set(value) - set(fields)
        if missing:
            raise TransitionSchemaError(f"{path} is missing {sorted(missing)}")
        if extra:
            raise TransitionSchemaError(f"{path} has undeclared fields {sorted(extra)}")
        for name in sorted(fields):
            _check_value(value[name], fields[name], f"{path}.{name}")
        return
    raise TransitionSchemaError(f"unknown descriptor kind {kind!r} at {path}")


def validate_values(values: Mapping[str, Any], schema: Mapping[str, Any], *, label: str) -> None:
    """Check concrete values against a declared schema, fail-closed."""
    if not isinstance(values, Mapping):
        raise TransitionSchemaError(f"{label} must be a mapping")
    missing = set(schema) - set(values)
    extra = set(values) - set(schema)
    if missing:
        raise TransitionSchemaError(f"{label} is missing declared fields {sorted(missing)}")
    if extra:
        raise TransitionSchemaError(f"{label} has undeclared fields {sorted(extra)}")
    for name in sorted(schema):
        _check_value(values[name], schema[name], f"{label}.{name}")


# --------------------------------------------------------- derived identity


def _sha256(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def code_digest(implementation: Callable[..., Any]) -> str:
    """Digest of the executable code object itself.

    Marshalling the code object covers the bytecode, constants and names, so
    editing the body or monkeypatching the attribute changes the identity. This
    is what ``inspect.getsource`` could not do: two closures from one factory
    share source text but not necessarily behaviour.
    """
    code = getattr(implementation, "__code__", None)
    if code is None:
        raise UnidentifiableTransition(
            "implementation has no code object; a registered transition must be a "
            "Python function defined in a deployed module"
        )
    try:
        return _sha256(marshal.dumps(code))
    except ValueError as exc:  # pragma: no cover - defensive
        raise UnidentifiableTransition(f"code object is not marshallable: {exc}") from exc


def module_receipt(implementation: Callable[..., Any]) -> dict[str, str]:
    """Bind the implementation to the file that defines it."""
    module = inspect.getmodule(implementation)
    path = getattr(module, "__file__", None) if module is not None else None
    if not path or not Path(path).is_file():
        raise UnidentifiableTransition(
            "cannot resolve the module file defining this implementation; a "
            "registered transition must live in a deployed source file"
        )
    return {
        "module": getattr(module, "__name__", "?"),
        "file": str(Path(path).resolve()),
        "file_sha256": _sha256(Path(path).read_bytes()),
        "qualname": getattr(implementation, "__qualname__", "?"),
    }


def dependency_receipt(names: Sequence[str]) -> dict[str, dict[str, str]]:
    """Resolve declared dependencies to versions and RECORD *content* hashes."""
    from importlib.metadata import PackageNotFoundError, distribution

    receipts: dict[str, dict[str, str]] = {}
    for name in sorted(set(names)):
        try:
            dist = distribution(name)
        except PackageNotFoundError as exc:
            raise UnidentifiableTransition(
                f"declared dependency {name!r} is not installed"
            ) from exc
        record = ""
        try:
            record = dist.read_text("RECORD") or dist.read_text("METADATA") or ""
        except Exception:  # pragma: no cover - metadata layout varies
            record = ""
        receipts[name] = {
            "version": dist.version,
            # Hash the RECORD *contents*, not the file names it lists.
            "record_sha256": _sha256(record.encode("utf-8")),
        }
    return receipts


def transition_identity(
    *,
    name: str,
    schema_version: int,
    input_schema: Mapping[str, Any],
    output_schema: Mapping[str, Any],
    code_sha256: str,
    module: Mapping[str, str],
    dependencies: Mapping[str, Mapping[str, str]],
    binds: Mapping[str, str],
) -> str:
    """Digest over everything that determines what a transition does."""
    canonical = json.dumps(
        {
            "name": name,
            "schema_version": schema_version,
            "input_schema": input_schema,
            "output_schema": output_schema,
            "code_sha256": code_sha256,
            "module": dict(module),
            "dependencies": {k: dict(v) for k, v in dependencies.items()},
            "binds": dict(binds),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return _sha256(canonical)


# --------------------------------------------------- canonical request identity


def _digest_value(digest: Any, value: Any, path: str) -> None:
    """Fold one request value into the digest, bit-exactly for tensors."""
    if torch.is_tensor(value):
        concrete = value.detach().to("cpu").contiguous()
        header = json.dumps(
            {"path": path, "dtype": str(concrete.dtype), "shape": list(concrete.shape)},
            sort_keys=True, separators=(",", ":"),
        ).encode("utf-8")
        payload = tensor_to_bytes(concrete)
        digest.update(b"T")
        digest.update(len(header).to_bytes(8, "big")); digest.update(header)
        digest.update(len(payload).to_bytes(8, "big")); digest.update(payload)
        return
    if isinstance(value, Mapping):
        digest.update(b"M")
        for key in sorted(value, key=str):
            digest.update(str(key).encode("utf-8"))
            _digest_value(digest, value[key], f"{path}.{key}")
        return
    if isinstance(value, (list, tuple)):
        digest.update(b"L")
        for index, item in enumerate(value):
            _digest_value(digest, item, f"{path}[{index}]")
        return
    digest.update(b"S")
    digest.update(
        json.dumps({"path": path, "v": value}, sort_keys=True,
                   separators=(",", ":"), default=repr).encode("utf-8")
    )


def canonical_request_digest(
    *,
    session_id: str,
    continuation_id: str,
    transition_id: str,
    transition_digest: str,
    schema_version: int,
    continuation_states: Mapping[str, str],
    expected_versions: Mapping[str, int],
    inputs: Mapping[str, Any],
    generators_consumed: Sequence[str] = (),
) -> str:
    """Digest of the *complete* invocation, not merely the code that runs it.

    Section 9 blocker 1 of the integration decision. Keying receipt replay on the
    transition identity alone means two requests that differ only in their inputs
    share a key: the second is answered with the first's outcome, never executes,
    and its caller sees success. Every field that can change the outcome is
    folded in here, tensors by their exact bytes, so a differing request produces
    a differing key and the store's existing collision check fires.
    """
    digest = hashlib.sha256()
    header = json.dumps(
        {
            "session_id": session_id,
            "continuation_id": continuation_id,
            "transition_id": transition_id,
            "transition_digest": transition_digest,
            "schema_version": schema_version,
            "continuation_states": {str(k): str(v) for k, v in continuation_states.items()},
            "expected_versions": {str(k): int(v) for k, v in expected_versions.items()},
            "generators_consumed": sorted(str(g) for g in generators_consumed),
        },
        sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")
    digest.update(len(header).to_bytes(8, "big"))
    digest.update(header)
    _digest_value(digest, dict(inputs), "inputs")
    return digest.hexdigest()


@dataclass(frozen=True)
class TransitionSpec:
    name: str
    digest: str
    schema_version: int
    input_schema: Mapping[str, Any]
    output_schema: Mapping[str, Any]
    code_sha256: str
    module: Mapping[str, str]
    dependencies: Mapping[str, Mapping[str, str]]
    binds: Mapping[str, str]
    implementation: Callable[..., Any] = field(compare=False, repr=False)
    generators_consumed: tuple[str, ...] = ()


# --------------------------------------------------------------- registry


class TransitionRegistry:
    """Registry addressed by a digest derived from the deployed artifact."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._specs: dict[str, TransitionSpec] = {}
        self._names: dict[str, set[str]] = {}

    def register(
        self,
        *,
        name: str,
        implementation: Callable[..., Any],
        input_schema: Mapping[str, Any],
        output_schema: Mapping[str, Any],
        schema_version: int = TRANSITION_SCHEMA_VERSION,
        dependencies: Sequence[str] = (),
        binds: Optional[Mapping[str, str]] = None,
        generators_consumed: Sequence[str] = (),
        expected_digest: Optional[str] = None,
    ) -> TransitionSpec:
        """Register a transition whose identity is derived, not asserted.

        Registering the identical deployed artifact twice is idempotent.
        ``expected_digest`` is verified against the derived identity and never
        used as content.
        """
        if not isinstance(name, str) or not name:
            raise TransitionRegistryError("transition name is required")
        if not callable(implementation):
            raise TransitionRegistryError("transition implementation must be callable")
        if isinstance(schema_version, bool) or not isinstance(schema_version, int):
            raise TransitionRegistryError("schema_version must be an integer")

        # A closure's behaviour depends on cell contents that no file hash can
        # see; the audit's collision used exactly that. Refuse rather than
        # pretend the identity covers it.
        if getattr(implementation, "__closure__", None):
            raise UnidentifiableTransition(
                f"{name!r} is a closure; its behaviour depends on captured cells that "
                "the deployed artifact does not determine. Register a module-level "
                "function and pass varying values as declared inputs or binds."
            )
        qualname = getattr(implementation, "__qualname__", "")
        if "<locals>" in qualname or "<lambda>" in qualname:
            raise UnidentifiableTransition(
                f"{name!r} is defined inside another scope ({qualname!r}); a registered "
                "transition must be a module-level function"
            )

        generators = tuple(str(item) for item in generators_consumed)
        if generators:
            raise UnsupportedTransition(
                f"transition {name!r} declares generator consumption "
                f"({', '.join(generators)}) but this contract does not carry RNG "
                "state: rng_not_carried"
            )

        plain_in = _plain_schema(input_schema, label="input")
        plain_out = _plain_schema(output_schema, label="output")
        code_sha = code_digest(implementation)
        module = module_receipt(implementation)
        deps = dependency_receipt(dependencies)
        declared_binds = {str(k): str(v) for k, v in dict(binds or {}).items()}

        digest = transition_identity(
            name=name,
            schema_version=schema_version,
            input_schema=plain_in,
            output_schema=plain_out,
            code_sha256=code_sha,
            module=module,
            dependencies=deps,
            binds=declared_binds,
        )
        if expected_digest is not None and expected_digest != digest:
            raise TransitionIdentityConflict(
                f"expected digest {expected_digest} does not match the derived identity "
                f"{digest} of transition {name!r}; the digest is verified, never trusted"
            )

        spec = TransitionSpec(
            name=name,
            digest=digest,
            schema_version=schema_version,
            input_schema=_freeze(plain_in),
            output_schema=_freeze(plain_out),
            code_sha256=code_sha,
            module=MappingProxyType(dict(module)),
            dependencies=_freeze(deps),
            binds=MappingProxyType(declared_binds),
            implementation=implementation,
            generators_consumed=generators,
        )
        with self._lock:
            existing = self._specs.get(digest)
            if existing is not None:
                # Identity is derived, so a hit means the same deployed artifact.
                # Verify rather than assume, and never hand back a different
                # implementation than the one the caller offered.
                if existing.code_sha256 != spec.code_sha256:
                    raise TransitionIdentityConflict(
                        f"digest {digest} is bound to code {existing.code_sha256} but "
                        f"{spec.code_sha256} was offered; refusing to substitute"
                    )
                if existing.implementation is not implementation:
                    raise TransitionIdentityConflict(
                        f"digest {digest} is already bound to a different function object "
                        f"with identical derived identity; refusing to substitute silently"
                    )
                return existing
            self._specs[digest] = spec
            self._names.setdefault(name, set()).add(digest)
        return spec

    def rebind(self, digest: str, implementation: Callable[..., Any]) -> None:
        """Explicitly refuse in-place rebinding of a registered digest."""
        with self._lock:
            existing = self._specs.get(digest)
        if existing is None:
            raise TransitionNotRegistered(f"transition digest {digest} is not registered")
        raise TransitionIdentityConflict(
            f"transition digest {digest} is bound to {existing.name!r} and cannot be "
            "rebound; deploy the new content and register its own digest"
        )

    def resolve(self, digest: str) -> TransitionSpec:
        if not isinstance(digest, str) or len(digest) != 64:
            raise TransitionNotRegistered("transition digest must be a SHA-256 hex digest")
        with self._lock:
            spec = self._specs.get(digest)
        if spec is None:
            raise TransitionNotRegistered(f"transition digest {digest} is not registered")
        return spec

    def digests_for_name(self, name: str) -> tuple[str, ...]:
        """Every digest registered under a label. A name is never an address."""
        with self._lock:
            return tuple(sorted(self._names.get(name, ())))

    def resolve_by_name(self, name: str) -> TransitionSpec:
        digests = self.digests_for_name(name)
        if not digests:
            raise TransitionNotRegistered(f"no transition registered under {name!r}")
        if len(digests) > 1:
            raise TransitionIdentityConflict(
                f"name {name!r} addresses {len(digests)} distinct implementations "
                f"({', '.join(d[:12] for d in digests)}); address by digest instead"
            )
        return self.resolve(digests[0])

    def __len__(self) -> int:
        with self._lock:
            return len(self._specs)


# --------------------------------------------------------------- admission


@dataclass(frozen=True)
class AdmittedTransition:
    spec: TransitionSpec
    inputs: dict


def admit_transition(
    registry: TransitionRegistry, request: Mapping[str, Any]
) -> AdmittedTransition:
    """Resolve and validate a transition request. Executes nothing."""
    if not isinstance(request, Mapping):
        raise TransitionSchemaError("transition request must be a mapping")

    spec = registry.resolve(request.get("transition_digest"))

    schema_version = request.get("schema_version")
    if schema_version != spec.schema_version:
        raise TransitionSchemaError(
            f"request declares schema version {schema_version!r} but transition "
            f"{spec.name!r} is registered at version {spec.schema_version}"
        )

    declared = tuple(request.get("generators_consumed", ()) or ())
    if declared:
        raise UnsupportedTransition(
            f"request declares generator consumption ({', '.join(map(str, declared))}) "
            "but this contract does not carry RNG state: rng_not_carried"
        )

    inputs = request.get("inputs", {})
    validate_values(inputs, spec.input_schema, label="inputs")
    # Request identity is defined over logical tensor values. Normalize the
    # delivered artifact to those same semantics so alias/layout differences
    # cannot change execution while colliding in the replay digest.
    owned_inputs = clone_owned_artifact(inputs)
    return AdmittedTransition(spec=spec, inputs=dict(owned_inputs))
