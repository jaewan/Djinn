"""state_program_pure_v1: finite effects policy for designated-state DAGs.

This is not the generic remoting capability policy or a general functionalizer.
It preserves the current GRU/Kalman/CG programs and simple pure arithmetic, with
empty kwargs and named read-only views. Entire DAGs are checked before borrowing;
the bounded executor resolves directly to reviewed native ATen overloads. Wire
operation strings remain unchanged so existing program/transition digests remain
valid. A legacy packet is still non-exact for strict capability admission.

The policy assumes the pinned trusted worker and plain tensor operands. It does
not certify arbitrary Tensor subclasses, dispatch modes, custom operators, RNG,
autograd programs, or all native effects from schema annotations alone.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Any, Mapping, Sequence

import torch

POLICY = "state_program_pure_v1"


class UnsafeStateProgramEffect(ValueError):
    """An operation is outside this worker's finite pure-program subset."""


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise UnsafeStateProgramEffect(f"{POLICY}: {message}")


def _reference(value: Any) -> bool:
    return type(value) is int and value >= 0


def _scalar(value: Any, *, integral: bool = False) -> bool:
    if not isinstance(value, dict) or set(value) != {"type", "value"}:
        return False
    if value["type"] != "scalar":
        return False
    scalar = value["value"]
    if integral:
        return type(scalar) is int
    return type(scalar) is int or (type(scalar) is float and math.isfinite(scalar))


def _shape(value: Any) -> bool:
    if not isinstance(value, dict) or set(value) != {"type", "value"}:
        return False
    items = value["value"]
    return value["type"] in {"list", "tuple"} and isinstance(items, list) and all(
        type(item) is int or _scalar(item, integral=True) for item in items
    )


def _optional_tensor(value: Any) -> bool:
    return _reference(value) or (
        isinstance(value, dict) and value.get("type") == "none"
        and set(value) <= {"type", "value"} and value.get("value") is None
    )


def _check_schema(operator: Any, qualified_name: str) -> None:
    """Annotations are a second fence, not the definition of the allowlist."""
    _require(isinstance(operator, torch._ops.OpOverload), "native ATen overload required")
    schema = operator._schema
    actual = schema.name + "." + (schema.overload_name or "default")
    _require(actual == qualified_name, "resolved schema identity changed")
    aliases = [item.alias_info for item in (*schema.arguments, *schema.returns)]
    _require(not schema.is_mutable and not any(
        alias is not None and alias.is_write for alias in aliases
    ), "mutable/write-alias schema refused")
    tags = {str(tag).split(".")[-1] for tag in operator.tags}
    _require(not any("nondeterministic" in tag for tag in tags)
             and not ({"maybe_aliasing_or_mutating", "inplace_view"} & tags),
             "RNG or unreviewed effect tag refused")
    _require(len(schema.returns) == 1 and str(schema.returns[0].type) == "Tensor",
             "one tensor return required")


@lru_cache(maxsize=32)
def _native(qualified_name: str):
    # No torch namespace, tensor-method, generic dispatcher or adapter fallback.
    name, overload = qualified_name.removeprefix("aten::").split(".")
    packet = getattr(torch.ops.aten, name, None)
    operator = getattr(packet, overload, None) if packet is not None else None
    _check_schema(operator, qualified_name)
    return operator


@dataclass(frozen=True)
class ResolvedEffectOperation:
    original_name: str
    qualified_name: str
    request_was_exact: bool
    operator: Any


def resolve_effect_operation(operation: Mapping[str, Any]) -> ResolvedEffectOperation:
    """Resolve only the finite selected argument forms; do not invoke anything."""
    name = operation.get("operation")
    _require(isinstance(name, str) and name.startswith("aten::"), "ATen name required")
    parts = name[6:].split(".")
    _require(len(parts) in (1, 2) and all(parts), "invalid overload identity")
    family = parts[0]
    overload = parts[1] if len(parts) == 2 else None
    inputs = operation.get("inputs")
    _require(isinstance(inputs, list), "operand list required")
    _require(operation.get("kwargs", {}) == {}, "kwargs, including out=, are refused")
    _require(operation.get("result_index") is None, "structured-result selection refused")

    if family in {"add", "sub", "mul", "div"}:
        _require(len(inputs) == 2 and _reference(inputs[0])
                 and (_reference(inputs[1]) or _scalar(inputs[1])),
                 "arithmetic requires tensor plus tensor/finite scalar")
        selected = overload or ("Tensor" if _reference(inputs[1]) else "Scalar")
        _require(selected in {"Tensor", "Scalar"}, "arithmetic overload is not read-only")
        _require(selected != "Scalar" or _scalar(inputs[1]), "Scalar overload needs literal")
    elif family in {"matmul", "dot"}:
        _require(len(inputs) == 2 and all(map(_reference, inputs)), "two tensor operands required")
        selected = overload or "default"
        _require(selected == "default", "only default read-only overload is supported")
    elif family in {"t", "linalg_inv"}:
        _require(len(inputs) == 1 and _reference(inputs[0]), "one tensor operand required")
        selected = overload or "default"
        _require(selected == "default", "only default read-only overload is supported")
    elif family == "gru_cell":
        _require(len(inputs) == 6 and all(map(_reference, inputs[:4]))
                 and all(map(_optional_tensor, inputs[4:])), "GRU operand form refused")
        selected = overload or "default"
        _require(selected == "default", "only default GRU overload is supported")
    elif family == "squeeze":
        _require(len(inputs) in (1, 2) and _reference(inputs[0])
                 and (len(inputs) == 1 or _scalar(inputs[1], integral=True)),
                 "squeeze requires tensor and optional literal dimension")
        selected = "default" if len(inputs) == 1 else "dim"
        _require(overload in (None, selected), "squeeze overload/arguments disagree")
    elif family == "unsqueeze":
        _require(len(inputs) == 2 and _reference(inputs[0]) and _scalar(inputs[1], integral=True),
                 "unsqueeze requires tensor and literal dimension")
        selected = overload or "default"
        _require(selected == "default", "unsqueeze overload refused")
    elif family == "view":
        _require(len(inputs) == 2 and _reference(inputs[0]) and _shape(inputs[1]),
                 "view requires tensor and literal integer shape")
        selected = overload or "default"
        _require(selected == "default", "view overload refused")
    else:
        raise UnsafeStateProgramEffect(f"{POLICY}: operator {name!r} is outside the pure subset")
    qualified = f"aten::{family}.{selected}"
    return ResolvedEffectOperation(name, qualified, overload is not None, _native(qualified))


def prepare_effect_program(operations: Sequence[Mapping[str, Any]]):
    """Finish effect and capability checks for every op before the first kernel."""
    from djinn.frontend.core.execution_mode import check_admitted
    resolved = [resolve_effect_operation(operation) for operation in operations]
    for item in resolved:
        # Canonicalizing known broad inputs does not invent an exact wire identity
        # or certify their overloads. Preserve strict legacy-identity refusal.
        check_admitted(item.qualified_name, exact=item.request_was_exact,
                       operation=item.original_name)
    return resolved
