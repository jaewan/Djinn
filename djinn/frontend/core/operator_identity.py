"""Exact operator identity, resolution, and invocation.

Djinn captures the ATen stream broadly. Executing it remotely is a separate
question from capturing it, and conflating the two produced a real defect: the
worker received a collapsed name such as ``aten::add`` and tried
``torch.ops.aten.add``, then ``torch.add``, then ``tensor.add()``, with each
attempt wrapped in ``except Exception``. A genuine shape error raised by the
correct ATen operation was therefore swallowed as evidence that the namespace
was wrong, and the caller was told the operation might not exist.

Those three callables do not share schemas, overloads, alias behavior, mutation
behavior, or exceptions, so guessing between them after an invocation failure is
semantic substitution.

This module implements capture-all, exact-dispatch instead:

* :class:`OperatorIdentity` preserves namespace, operator name, overload name,
  the canonical schema string, and a schema hash, so ``aten::add.Tensor`` and
  ``aten::view.default`` never collapse to ``aten::add`` / ``aten::view``.
* :func:`resolve` performs lookup **without invoking**. Only lookup failures
  raise :class:`UnsupportedOperatorError`.
* :func:`invoke` calls the resolved callable exactly once and lets its exception
  propagate unchanged. There is no fallback after resolution.

The result is that an unsupported operator is reported as unsupported, and a
supported operator's own error reaches the application as PyTorch raised it.
"""

from __future__ import annotations

import hashlib
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Callable

import torch

__all__ = [
    "OperatorIdentity",
    "UnsupportedOperatorError",
    "identity_from_callable",
    "parse_qualified_name",
    "resolve",
    "invoke",
    "schema_hash",
    "record_capture_identity",
    "consume_capture_identity",
]


class UnsupportedOperatorError(NotImplementedError):
    """Raised when an operator cannot be *resolved*.

    Deliberately never raised for a failure that happens after resolution: once
    an operator is resolved, its own exception is the answer.
    """

    def __init__(self, qualified_name: str, tried: list[str], reason: str = ""):
        self.qualified_name = qualified_name
        self.tried = tried
        detail = f" ({reason})" if reason else ""
        super().__init__(
            f"Djinn cannot resolve operator {qualified_name!r}{detail}. "
            f"Resolution attempted: {', '.join(tried) if tried else 'none'}. "
            "This is a resolution failure, not an execution failure: no operator "
            "was invoked."
        )


def schema_hash(schema_str: str) -> str:
    """Stable short digest of a canonical schema string."""
    return hashlib.sha256(schema_str.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class OperatorIdentity:
    """Exact identity of one captured operator.

    ``overload`` is the ATen overload name -- ``"default"``, ``"Tensor"``,
    ``"int"`` -- or ``None`` when the capture path only preserved the operator
    packet. ``None`` means "let PyTorch pick the overload", which is still exact
    dispatch: PyTorch performs its own resolution and raises its own errors. It
    does **not** mean "try another namespace".
    """

    namespace: str
    name: str
    overload: str | None = None
    schema: str | None = None
    schema_digest: str | None = None

    @property
    def qualified_name(self) -> str:
        base = f"{self.namespace}::{self.name}"
        return f"{base}.{self.overload}" if self.overload else base

    def to_dict(self) -> dict[str, Any]:
        return {
            "namespace": self.namespace,
            "name": self.name,
            "overload": self.overload,
            "schema": self.schema,
            "schema_digest": self.schema_digest,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "OperatorIdentity":
        return cls(
            namespace=payload["namespace"],
            name=payload["name"],
            overload=payload.get("overload"),
            schema=payload.get("schema"),
            schema_digest=payload.get("schema_digest"),
        )


def identity_from_callable(func: Any) -> OperatorIdentity | None:
    """Derive exact identity from a ``torch._ops`` object seen at capture time.

    Returns ``None`` for callables that are not torch operators (plain Python
    functions, tensor methods reached through other paths), so the caller can
    decide what to do rather than having a guess made for it.
    """
    # torch._ops.OpOverload -- the object __torch_dispatch__ receives.
    if hasattr(func, "_schema") and hasattr(func, "_overloadname"):
        schema = str(func._schema)
        qualified = schema.split("(", 1)[0]
        namespace, _, name_with_overload = qualified.partition("::")
        name = name_with_overload.split(".", 1)[0]
        overload = func._overloadname or "default"
        return OperatorIdentity(
            namespace=namespace or "aten",
            name=name,
            overload=overload,
            schema=schema,
            schema_digest=schema_hash(schema),
        )

    # torch._ops.OpOverloadPacket -- no single schema.
    if hasattr(func, "_qualified_op_name"):
        qualified = func._qualified_op_name.replace(".", "::") if "::" not in func._qualified_op_name else func._qualified_op_name
        namespace, _, name = qualified.partition("::")
        return OperatorIdentity(namespace=namespace or "aten", name=name)

    return None


def parse_qualified_name(operation: str) -> OperatorIdentity:
    """Parse a wire operation string into an identity.

    Accepts both the exact form ``aten::view.default`` and the legacy collapsed
    form ``aten::view`` that older captures emit. The legacy form yields
    ``overload=None``, which resolves to the operator packet and lets PyTorch
    perform overload resolution -- correct, and still without cross-namespace
    guessing.
    """
    text = operation.strip()
    namespace = "aten"
    if "::" in text:
        namespace, _, text = text.partition("::")
    if "." in text:
        name, _, overload = text.partition(".")
        return OperatorIdentity(namespace=namespace, name=name, overload=overload or None)
    return OperatorIdentity(namespace=namespace, name=text)


def resolve(
    identity: OperatorIdentity,
    *,
    allow_torch_namespace: bool = True,
    first_input: Any = None,
) -> Callable:
    """Look the operator up. Never invokes it.

    Resolution order, each step a pure lookup:

    1. ``torch.ops.<namespace>.<name>.<overload>`` when an overload is named;
    2. ``torch.ops.<namespace>.<name>`` (the packet), only when no overload was
       named by the capture;
    3. ``torch.<name>``, only when the operator is absent from ``torch.ops``
       entirely -- this covers captured names that are torch-level functions
       rather than ATen operators;
    4. ``type(first_input).<name>`` when the name is a tensor method with no
       operator or torch-level function, such as ``cpu`` or ``item``.

    Steps 3 and 4 are *resolution* fallbacks, not execution fallbacks. They are
    reached only when the earlier lookups found nothing -- never because an
    invocation failed. That distinction is the whole point of this module.
    """
    tried: list[str] = []

    ops_ns = getattr(torch.ops, identity.namespace, None)
    if ops_ns is not None:
        packet = getattr(ops_ns, identity.name, None)
        if packet is not None:
            if identity.overload:
                tried.append(f"torch.ops.{identity.namespace}.{identity.name}.{identity.overload}")
                overload = getattr(packet, identity.overload, None)
                if overload is not None:
                    if identity.schema_digest:
                        actual = schema_hash(str(overload._schema))
                        if actual != identity.schema_digest:
                            raise UnsupportedOperatorError(
                                identity.qualified_name,
                                tried,
                                reason=(
                                    "schema digest mismatch: the worker's PyTorch build "
                                    f"has {actual}, the request declared {identity.schema_digest}"
                                ),
                            )
                    return overload
                raise UnsupportedOperatorError(
                    identity.qualified_name,
                    tried,
                    reason="the captured exact overload is absent on this worker",
                )
            tried.append(f"torch.ops.{identity.namespace}.{identity.name}")
            return packet

    if allow_torch_namespace and identity.namespace == "aten":
        tried.append(f"torch.{identity.name}")
        torch_level = getattr(torch, identity.name, None)
        if callable(torch_level):
            return torch_level

        if first_input is not None:
            tried.append(f"{type(first_input).__name__}.{identity.name}()")
            method = getattr(type(first_input), identity.name, None)
            if callable(method):
                return method

    raise UnsupportedOperatorError(identity.qualified_name, tried)


def invoke(resolved: Callable, args: list[Any], kwargs: dict[str, Any]) -> Any:
    """Invoke a resolved operator exactly once and propagate its exception.

    This function exists so the "invoke once, do not guess again" rule has a
    single place to live and a single place to be audited.
    """
    return resolved(*args, **kwargs)


# --------------------------------------------------------------------------
# Capture-time identity handoff
# --------------------------------------------------------------------------
#
# ``LazyTensor`` derives its operation string in ``_normalize_op_name(func)``,
# which is the one place in capture that still holds the real ``OpOverload``.
# Everything downstream sees only the collapsed string, which is how
# ``aten::add.Tensor`` reached the worker as ``aten::add`` and made strict-mode
# admission impossible.
#
# The exact identity is therefore recorded there and *consumed* once by the
# LazyTensor constructor. Consumption -- rather than a plain read -- is what makes
# staleness impossible: each capture records exactly one identity and each
# construction takes at most one. A construction whose operation string does not
# match the recorded identity clears it instead of adopting it, so
# ``aten::add.Scalar`` can never inherit ``aten::add.Tensor``'s identity.

_pending: ContextVar[tuple[str, "OperatorIdentity"] | None] = ContextVar(
    "djinn_pending_operator_identity", default=None
)


def record_capture_identity(operation: str, identity: "OperatorIdentity | None") -> None:
    _pending.set((operation, identity) if identity is not None else None)


def consume_capture_identity(operation: str) -> "OperatorIdentity | None":
    """Take the identity recorded for ``operation``, clearing it either way."""
    pending = _pending.get()
    _pending.set(None)
    if pending is None:
        return None
    recorded_operation, identity = pending
    if recorded_operation != operation:
        return None
    return identity
