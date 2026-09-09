"""Execution modes and worker-authoritative capability policy.

Djinn captures the ATen surface broadly, and that breadth is the point. Breadth
is not a correctness claim, so the two are separated by mode:

``BROAD`` (default)
    Attempt any operator that resolves exactly on the worker and propagate its
    real behavior. This is how coverage is discovered.
``STRICT``
    Admit only operators that have reached a required
    :class:`~djinn.frontend.core.capability_manifest.CapabilityLevel`, refusing
    anything below it with a typed error.

Two properties this module must have, both learned the hard way:

**Async isolation.** The first version used ``threading.local()``. Concurrent
asyncio tasks share an OS thread, so strict and broad state leaked between them
and a measured region could silently execute under another task's policy. State
is now held in ``ContextVar``s carrying *immutable* values, so a ``set()`` in one
task cannot be observed by another. (``AsyncLocal`` is ContextVar-backed but
stores a mutable dict that child contexts share by reference, which is fine for
its callers and not fine here.)

**Worker authority.** Strict mode must be enforced where execution happens. A
client context manager is a local convenience and must never be the thing a
paper claim rests on, because a client could simply not enter it. The worker
binds a :class:`WorkerCapabilityPolicy` at startup — mode, required level,
manifest digest, and the PyTorch/operator-schema digest the manifest was derived
from — refuses to start if the configured manifest is absent or mismatched, and
combines its policy with any client request by taking the **stricter** of the
two. A client can tighten policy; it can never weaken it.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path

import torch

from .capability_manifest import CapabilityLevel, CapabilityManifest, load_manifest

__all__ = [
    "CapabilityDecision",
    "CapabilityPolicyError",
    "collect_decisions",
    "ExecutionMode",
    "MissingOperatorIdentityError",
    "OperatorNotAdmittedError",
    "WorkerCapabilityPolicy",
    "bind_worker_policy",
    "check_admitted",
    "current_mode",
    "effective_policy",
    "get_worker_policy",
    "manifest_digest",
    "required_level",
    "set_manifest",
    "strict_mode",
]


class ExecutionMode:
    BROAD = "broad"
    STRICT = "strict"


class OperatorNotAdmittedError(RuntimeError):
    """An operator resolves but has not been validated to the required level.

    Deliberately distinct from ``UnsupportedOperatorError`` ("no such operator").
    Conflating them would hide the difference between a missing feature and an
    unvalidated one.
    """

    def __init__(self, qualified_name: str, level: str, required: str, *, digest: str | None = None):
        self.qualified_name = qualified_name
        self.level = level
        self.required = required
        self.manifest_digest = digest
        super().__init__(
            f"Capability policy refuses {qualified_name!r}: level {level} is below "
            f"the required {required}"
            + (f" (manifest {digest[:12]})" if digest else "")
            + ". Broad mode may attempt it; strict mode requires it to be in the "
            "certified closure."
        )


class MissingOperatorIdentityError(RuntimeError):
    """Strict mode received a request with no exact operator identity.

    Deliberately distinct from both ``UnsupportedOperatorError`` ("no such
    operator") and ``OperatorNotAdmittedError`` ("resolves but unvalidated").
    Strict mode must never infer an overload from argument types: an inferred
    overload is a guess, and a guess is what the capability manifest exists to
    eliminate. Broad mode accepts identity-less legacy requests.
    """

    def __init__(self, operation: str):
        self.operation = operation
        super().__init__(
            f"Strict mode requires exact operator identity for {operation!r}, and "
            "the request carried none. Djinn will not infer an overload. Run in "
            "broad mode to attempt it."
        )


class CapabilityPolicyError(RuntimeError):
    """Raised when the configured policy cannot be honored as configured."""


def manifest_digest(manifest: CapabilityManifest) -> str:
    """Stable digest over the manifest's admission-relevant content.

    Covers each entry's qualified name, schema digest, and level -- the three
    things an admission decision depends on -- so a receipt naming a digest names
    exactly the policy that was applied.
    """
    payload = [
        [name, entry.schema_digest, entry.level]
        for name, entry in sorted(manifest.entries.items())
    ]
    blob = json.dumps(
        {"torch_version": manifest.torch_version, "entries": payload},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def operator_schema_digest() -> str:
    """Digest of this build's ATen schema surface.

    A manifest is only meaningful against the operator set it was derived from.
    If PyTorch changes underneath, admission decisions made against the old
    manifest are not the decisions they claim to be.
    """
    names = []
    ops_ns = torch.ops.aten
    for packet_name in sorted(dir(ops_ns)):
        if packet_name.startswith("_"):
            continue
        packet = getattr(ops_ns, packet_name, None)
        overloads = getattr(packet, "overloads", None)
        if overloads is None:
            continue
        try:
            for overload_name in sorted(overloads()):
                overload = getattr(packet, overload_name, None)
                schema = getattr(overload, "_schema", None)
                if schema is not None:
                    names.append(f"{packet_name}.{overload_name}:{schema}")
        except Exception:  # noqa: BLE001 - enumeration must not break the digest
            continue
    blob = "\n".join(names)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class WorkerCapabilityPolicy:
    """The policy the worker enforces, bound once at startup."""

    mode: str
    required_level: str
    manifest: CapabilityManifest
    manifest_digest: str
    torch_version: str
    operator_schema_digest: str

    def describe(self) -> dict:
        return {
            "mode": self.mode,
            "required_level": self.required_level,
            "manifest_digest": self.manifest_digest,
            "torch_version": self.torch_version,
            "operator_schema_digest": self.operator_schema_digest,
        }


@dataclass(frozen=True)
class CapabilityDecision:
    """What admission decided, for the execution receipt."""

    qualified_name: str
    level: str
    required_level: str
    mode: str
    admitted: bool
    manifest_digest: str | None
    reason: str

    def to_dict(self) -> dict:
        return {
            "qualified_name": self.qualified_name,
            "level": self.level,
            "required_level": self.required_level,
            "mode": self.mode,
            "admitted": self.admitted,
            "manifest_digest": self.manifest_digest,
            "reason": self.reason,
        }


# --------------------------------------------------------------------------
# Context state. Immutable values only, so tasks cannot observe each other.
# --------------------------------------------------------------------------
_mode: ContextVar[str] = ContextVar("djinn_execution_mode", default=ExecutionMode.BROAD)
# `None` means "this context made no request". Defaulting to the strictest level
# would silently override a worker configured at a lower bar, which inverts the
# authority relationship this module exists to establish.
_required: ContextVar[str | None] = ContextVar(
    "djinn_required_capability_level", default=None
)
_client_manifest: ContextVar[CapabilityManifest | None] = ContextVar(
    "djinn_client_manifest", default=None
)

_worker_policy: WorkerCapabilityPolicy | None = None
_digest_cache: dict[int, str] = {}


def _cached_digest(manifest: CapabilityManifest | None) -> str | None:
    if manifest is None:
        return None
    key = id(manifest)
    cached = _digest_cache.get(key)
    if cached is None:
        cached = manifest_digest(manifest)
        _digest_cache[key] = cached
    return cached


def bind_worker_policy(
    *,
    mode: str | None = None,
    level: str | None = None,
    manifest_path: str | Path | None = None,
    expected_manifest_digest: str | None = None,
    expected_operator_schema_digest: str | None = None,
) -> WorkerCapabilityPolicy | None:
    """Bind the worker's capability policy at startup.

    Configuration comes from arguments or, failing that, the environment:
    ``DJINN_EXECUTION_MODE``, ``DJINN_REQUIRED_CAPABILITY_LEVEL``,
    ``DJINN_CAPABILITY_MANIFEST``, ``DJINN_CAPABILITY_MANIFEST_DIGEST``,
    ``DJINN_OPERATOR_SCHEMA_DIGEST``.

    Returns ``None`` in broad mode with no manifest configured, which is the
    ordinary development case. Raises :class:`CapabilityPolicyError` when strict
    mode is requested and the manifest is absent, unreadable, or does not match a
    declared digest -- refusing startup rather than enforcing a policy that is
    not the one that was configured.
    """
    global _worker_policy

    mode = (mode or os.environ.get("DJINN_EXECUTION_MODE") or ExecutionMode.BROAD).lower()
    level = level or os.environ.get(
        "DJINN_REQUIRED_CAPABILITY_LEVEL", CapabilityLevel.APPLICATION_CERTIFIED
    )
    path = manifest_path or os.environ.get("DJINN_CAPABILITY_MANIFEST")
    expected_manifest_digest = expected_manifest_digest or os.environ.get(
        "DJINN_CAPABILITY_MANIFEST_DIGEST"
    )
    expected_operator_schema_digest = expected_operator_schema_digest or os.environ.get(
        "DJINN_OPERATOR_SCHEMA_DIGEST"
    )

    if mode not in (ExecutionMode.BROAD, ExecutionMode.STRICT):
        raise CapabilityPolicyError(
            f"unknown execution mode {mode!r}; expected 'broad' or 'strict'"
        )
    if level not in CapabilityLevel.ORDER:
        raise CapabilityPolicyError(
            f"unknown capability level {level!r}; expected one of {CapabilityLevel.ORDER}"
        )

    if mode == ExecutionMode.BROAD and path is None:
        _worker_policy = None
        return None

    if path is None:
        raise CapabilityPolicyError(
            "strict mode requires DJINN_CAPABILITY_MANIFEST. Enforcing nothing "
            "while reporting strict mode is not strict."
        )
    resolved = Path(path)
    if not resolved.exists():
        raise CapabilityPolicyError(f"capability manifest not found: {resolved}")

    manifest = load_manifest(resolved)
    digest = manifest_digest(manifest)
    if expected_manifest_digest and digest != expected_manifest_digest:
        raise CapabilityPolicyError(
            f"capability manifest digest mismatch: computed {digest}, configured "
            f"{expected_manifest_digest}. The policy in force would not be the "
            "policy that was declared."
        )

    schema_digest = operator_schema_digest()
    if expected_operator_schema_digest and schema_digest != expected_operator_schema_digest:
        raise CapabilityPolicyError(
            f"operator schema digest mismatch: this build is {schema_digest}, the "
            f"manifest was declared against {expected_operator_schema_digest}. "
            "Admission decisions would not mean what the manifest says."
        )
    if manifest.torch_version != torch.__version__:
        raise CapabilityPolicyError(
            f"manifest was generated against torch {manifest.torch_version}; this "
            f"worker runs {torch.__version__}"
        )

    _worker_policy = WorkerCapabilityPolicy(
        mode=mode,
        required_level=level,
        manifest=manifest,
        manifest_digest=digest,
        torch_version=manifest.torch_version,
        operator_schema_digest=schema_digest,
    )
    return _worker_policy


def get_worker_policy() -> WorkerCapabilityPolicy | None:
    return _worker_policy


def set_manifest(manifest: CapabilityManifest | None) -> None:
    """Install a manifest for client-side strict regions (tests, harnesses)."""
    _client_manifest.set(manifest)


def current_mode() -> str:
    """The effective mode: the stricter of worker policy and this context."""
    return effective_policy()[0]


def required_level() -> str:
    return effective_policy()[1]


def effective_policy() -> tuple[str, str, CapabilityManifest | None, str | None]:
    """Combine worker policy with this context's request, stricter wins.

    A client may tighten -- ask for strict when the worker is broad, or ask for a
    higher level -- and can never loosen. That asymmetry is what makes the
    worker's policy authoritative.
    """
    worker = _worker_policy
    ctx_mode = _mode.get()
    ctx_level = _required.get()
    ctx_manifest = _client_manifest.get()

    if worker is None:
        # A receipt must always be able to name the policy that was applied, so a
        # client-only manifest gets a digest too. Memoized: the digest is over the
        # whole manifest and this is on the per-operation path.
        return (
            ctx_mode,
            ctx_level or CapabilityLevel.APPLICATION_CERTIFIED,
            ctx_manifest,
            _cached_digest(ctx_manifest),
        )

    mode = (
        ExecutionMode.STRICT
        if ExecutionMode.STRICT in (worker.mode, ctx_mode)
        else ExecutionMode.BROAD
    )
    if ctx_level is None:
        level = worker.required_level
    else:
        level = (
            worker.required_level
            if CapabilityLevel.rank(worker.required_level) >= CapabilityLevel.rank(ctx_level)
            else ctx_level
        )
    # The worker's manifest is authoritative whenever it has one.
    return mode, level, worker.manifest, worker.manifest_digest


@contextlib.contextmanager
def strict_mode(
    *,
    manifest: CapabilityManifest | None = None,
    level: str = CapabilityLevel.APPLICATION_CERTIFIED,
):
    """Run a region in strict mode at ``level``.

    Scoped and context-isolated: concurrent tasks do not inherit each other's
    policy. A strict region with neither a worker policy nor a manifest is a
    configuration error, not a silent pass-through.
    """
    if manifest is None and _worker_policy is None and _client_manifest.get() is None:
        raise CapabilityPolicyError(
            "strict_mode requires a capability manifest; pass manifest=, call "
            "set_manifest(), or bind a worker policy. Enforcing nothing is not strict."
        )

    mode_token = _mode.set(ExecutionMode.STRICT)
    level_token = _required.set(level)
    manifest_token = _client_manifest.set(manifest) if manifest is not None else None
    try:
        yield
    finally:
        _mode.reset(mode_token)
        _required.reset(level_token)
        if manifest_token is not None:
            _client_manifest.reset(manifest_token)


_collector: ContextVar[tuple | None] = ContextVar("djinn_capability_collector", default=None)


@contextlib.contextmanager
def collect_decisions():
    """Collect every admission decision made inside this region.

    The worker opens one of these per request so the execution receipt can name
    the exact overloads it ran, the capability decision for each, the required
    level, and the manifest digest in force. A receipt that omits this cannot be
    audited against the policy it claims to have enforced.
    """
    sink: list[CapabilityDecision] = []
    token = _collector.set(tuple([sink]))
    try:
        yield sink
    finally:
        _collector.reset(token)


def _record(decision: CapabilityDecision) -> CapabilityDecision:
    holder = _collector.get()
    if holder is not None:
        holder[0].append(decision)
    return decision


def check_admitted(
    qualified_name: str, *, exact: bool = True, operation: str | None = None
) -> CapabilityDecision:
    """Decide admission and return the decision for the execution receipt.

    ``exact`` is False when the caller could only supply a collapsed packet name,
    which strict mode refuses rather than resolving by inference.
    """
    mode, level, manifest, digest = effective_policy()

    if mode == ExecutionMode.STRICT and not exact:
        raise MissingOperatorIdentityError(operation or qualified_name)

    if mode != ExecutionMode.STRICT:
        return _record(CapabilityDecision(
            qualified_name=qualified_name,
            level=manifest.level_of(qualified_name) if manifest else CapabilityLevel.NONE,
            required_level=level,
            mode=mode,
            admitted=True,
            manifest_digest=digest,
            reason="broad mode: any exactly resolvable operator is attempted",
        ))

    if manifest is None:
        raise CapabilityPolicyError(
            "strict mode is active with no manifest in force; refusing rather than "
            "admitting everything"
        )

    actual = manifest.level_of(qualified_name)
    admitted = CapabilityLevel.at_least(actual, level)
    decision = CapabilityDecision(
        qualified_name=qualified_name,
        level=actual,
        required_level=level,
        mode=mode,
        admitted=admitted,
        manifest_digest=digest,
        reason=(
            f"level {actual} satisfies {level}"
            if admitted
            else f"level {actual} is below {level}"
        ),
    )
    _record(decision)
    if not admitted:
        raise OperatorNotAdmittedError(qualified_name, actual, level, digest=digest)
    return decision
