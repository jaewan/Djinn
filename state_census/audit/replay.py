"""Deterministic comparison policy for paired suffix replay."""

from dataclasses import dataclass, fields, is_dataclass, replace
import hashlib
import json
import math
from typing import Any, Mapping, Optional, Tuple

import torch

from .records import ReplayVerdict


@dataclass(frozen=True)
class ComparisonPolicy:
    float_rtol: float = 1e-5
    float_atol: float = 1e-7
    equal_nan: bool = True
    require_tensor_dtype: bool = True
    require_sequence_type: bool = True
    tolerant_components: Tuple[str, ...] = ("outputs",)

    def __post_init__(self) -> None:
        for name in ("float_rtol", "float_atol"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError("comparison tolerances must be finite and non-negative")
        for name in ("equal_nan", "require_tensor_dtype", "require_sequence_type"):
            if type(getattr(self, name)) is not bool:
                raise ValueError("{} must be a boolean".format(name))
        allowed = {
            "outputs",
            "exported_state",
            "rng_state",
            "side_effects",
            "alias_signature",
        }
        if (
            type(self.tolerant_components) is not tuple
            or tuple(sorted(set(self.tolerant_components)))
            != self.tolerant_components
            or any(component not in allowed for component in self.tolerant_components)
        ):
            raise ValueError("tolerant_components must be unique replay component names")

    @property
    def canonical_sha256(self) -> str:
        payload = {
            "equal_nan": self.equal_nan,
            "float_atol": float(self.float_atol),
            "float_rtol": float(self.float_rtol),
            "require_sequence_type": self.require_sequence_type,
            "require_tensor_dtype": self.require_tensor_dtype,
            "tolerant_components": list(self.tolerant_components),
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
        return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class AliasView:
    """Replica-independent alias partition and view geometry for one root."""

    root_path: str
    alias_group: int
    storage_offset_elements: int
    shape: Tuple[int, ...]
    stride: Tuple[int, ...]

    def __post_init__(self) -> None:
        if type(self.root_path) is not str or not self.root_path:
            raise ValueError("root_path must be a non-empty string")
        if type(self.alias_group) is not int or self.alias_group < 0:
            raise ValueError("alias_group must be non-negative")
        if type(self.storage_offset_elements) is not int or self.storage_offset_elements < 0:
            raise ValueError("storage_offset_elements must be non-negative")
        if type(self.shape) is not tuple or any(type(item) is not int or item < 0 for item in self.shape):
            raise ValueError("shape must contain non-negative integers")
        if type(self.stride) is not tuple or any(type(item) is not int for item in self.stride):
            raise ValueError("stride must contain integers")
        if len(self.shape) != len(self.stride):
            raise ValueError("shape and stride ranks must match")


@dataclass(frozen=True)
class ReplayObservation:
    completed: bool
    outputs: Any
    exported_state: Any
    rng_state: Any
    side_effects: Tuple[Any, ...]
    alias_signature: Tuple[AliasView, ...]
    declared_components: Tuple[str, ...]
    exception_type: Optional[str] = None

    def __post_init__(self) -> None:
        if type(self.completed) is not bool:
            raise ValueError("completed must be a boolean")
        if self.completed and self.exception_type is not None:
            raise ValueError("completed observations cannot carry an exception")
        if not self.completed and not self.exception_type:
            raise ValueError("incomplete observations require exception_type")
        if type(self.side_effects) is not tuple:
            raise ValueError("side_effects must be a tuple")
        if type(self.alias_signature) is not tuple:
            raise ValueError("alias_signature must be a tuple")
        if any(type(view) is not AliasView for view in self.alias_signature):
            raise ValueError("alias_signature must contain AliasView records")
        paths = tuple(view.root_path for view in self.alias_signature)
        if tuple(sorted(paths)) != paths or len(set(paths)) != len(paths):
            raise ValueError("alias_signature must have unique root-sorted paths")
        required = (
            "outputs",
            "exported_state",
            "rng_state",
            "side_effects",
            "alias_signature",
        )
        if (
            type(self.declared_components) is not tuple
            or self.declared_components != required
        ):
            raise ValueError("deep replay must declare all five frozen observation surfaces")


@dataclass(frozen=True)
class ReplayComparison:
    verdict: ReplayVerdict
    control_valid: bool
    divergence_components: Tuple[str, ...]


def _compare_value(
    expected: Any,
    actual: Any,
    policy: ComparisonPolicy,
    path: str,
    differences: list,
) -> None:
    if isinstance(expected, torch.Tensor) or isinstance(actual, torch.Tensor):
        if not isinstance(expected, torch.Tensor) or not isinstance(actual, torch.Tensor):
            differences.append(path + ":tensor_type")
            return
        if tuple(expected.shape) != tuple(actual.shape):
            differences.append(path + ":tensor_shape")
            return
        if policy.require_tensor_dtype and expected.dtype != actual.dtype:
            differences.append(path + ":tensor_dtype")
            return
        left = expected.detach().cpu()
        right = actual.detach().cpu()
        if left.dtype.is_floating_point or left.dtype.is_complex:
            equal = torch.allclose(
                left,
                right,
                rtol=policy.float_rtol,
                atol=policy.float_atol,
                equal_nan=policy.equal_nan,
            )
        else:
            equal = torch.equal(left, right)
        if not equal:
            differences.append(path + ":tensor_value")
        return

    if is_dataclass(expected) or is_dataclass(actual):
        if not is_dataclass(expected) or not is_dataclass(actual) or type(expected) is not type(actual):
            differences.append(path + ":dataclass_type")
            return
        for item in fields(expected):
            _compare_value(
                getattr(expected, item.name),
                getattr(actual, item.name),
                policy,
                path + "." + item.name,
                differences,
            )
        return

    if isinstance(expected, Mapping) or isinstance(actual, Mapping):
        if not isinstance(expected, Mapping) or not isinstance(actual, Mapping):
            differences.append(path + ":mapping_type")
            return
        if set(expected) != set(actual):
            differences.append(path + ":mapping_keys")
            return
        for key in sorted(expected, key=lambda value: (type(value).__name__, repr(value))):
            _compare_value(
                expected[key], actual[key], policy, path + "[{!r}]".format(key), differences
            )
        return

    if isinstance(expected, (list, tuple)) or isinstance(actual, (list, tuple)):
        if not isinstance(expected, (list, tuple)) or not isinstance(actual, (list, tuple)):
            differences.append(path + ":sequence_type")
            return
        if policy.require_sequence_type and type(expected) is not type(actual):
            differences.append(path + ":sequence_type")
            return
        if len(expected) != len(actual):
            differences.append(path + ":sequence_length")
            return
        for index, (left, right) in enumerate(zip(expected, actual)):
            _compare_value(left, right, policy, path + "[{}]".format(index), differences)
        return

    if type(expected) is float or type(actual) is float:
        if type(expected) not in (float, int) or type(actual) not in (float, int):
            differences.append(path + ":scalar_type")
            return
        if not math.isclose(
            float(expected),
            float(actual),
            rel_tol=policy.float_rtol,
            abs_tol=policy.float_atol,
        ):
            differences.append(path + ":scalar_value")
        return

    try:
        equal = expected == actual
        if isinstance(equal, torch.Tensor):
            equal = bool(torch.all(equal).item())
        else:
            equal = bool(equal)
    except Exception:
        equal = False
    if not equal:
        differences.append(path + ":value")


def compare_replay_observations(
    native: ReplayObservation,
    control: ReplayObservation,
    intervention: ReplayObservation,
    policy: ComparisonPolicy = ComparisonPolicy(),
) -> ReplayComparison:
    """Compare every declared replay surface, not outputs alone."""

    if not native.completed or not control.completed:
        return ReplayComparison(
            verdict=ReplayVerdict.INCONCLUSIVE,
            control_valid=False,
            divergence_components=(
                "native_execution" if not native.completed else "checkpoint_control_execution",
            ),
        )
    if native.declared_components != control.declared_components:
        return ReplayComparison(
            verdict=ReplayVerdict.INCONCLUSIVE,
            control_valid=False,
            divergence_components=("checkpoint_control_coverage",),
        )

    control_differences = []
    for name in native.declared_components:
        component_differences = []
        component_policy = (
            policy
            if name in policy.tolerant_components
            else replace(policy, float_rtol=0, float_atol=0)
        )
        _compare_value(
            getattr(native, name),
            getattr(control, name),
            component_policy,
            name,
            component_differences,
        )
        if component_differences:
            control_differences.append("checkpoint_control:" + name)
    if control_differences:
        return ReplayComparison(
            verdict=ReplayVerdict.INCONCLUSIVE,
            control_valid=False,
            divergence_components=tuple(control_differences),
        )
    if not intervention.completed:
        return ReplayComparison(
            verdict=ReplayVerdict.EXECUTION_ERROR,
            control_valid=True,
            divergence_components=("intervention_execution",),
        )

    if intervention.declared_components != control.declared_components:
        return ReplayComparison(
            verdict=ReplayVerdict.DIFFERENT,
            control_valid=True,
            divergence_components=("intervention_coverage",),
        )

    differences = []
    for name in control.declared_components:
        component_differences = []
        component_policy = (
            policy
            if name in policy.tolerant_components
            else replace(policy, float_rtol=0, float_atol=0)
        )
        _compare_value(
            getattr(control, name),
            getattr(intervention, name),
            component_policy,
            name,
            component_differences,
        )
        if component_differences:
            differences.append(name)
    return ReplayComparison(
        verdict=ReplayVerdict.DIFFERENT if differences else ReplayVerdict.EQUIVALENT,
        control_valid=True,
        divergence_components=tuple(differences),
    )
