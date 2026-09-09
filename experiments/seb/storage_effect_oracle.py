"""Local storage/effect oracle for the prospectively frozen H-SEB study.

The oracle executes native eager PyTorch once under ``TorchDispatchMode``.  It does
not emulate operators and is not a LazyTensor repair.  ATen schemas supply candidate
read/write/alias effects; runtime storage observations and ``ContinuationBundle``
snapshots check the externally visible topology and mutation.

Storage implementation pointers are used only to correlate objects during one
process execution.  They never become serialized or durable identities; callers
mint the logical storage IDs and versions used by compatibility decisions.
"""

from __future__ import annotations

import hashlib
import inspect
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Mapping, Sequence

import torch
from torch.utils import _pytree as pytree
from torch.utils._python_dispatch import TorchDispatchMode

from djinn.core.continuation_bundle import build_continuation
from djinn.frontend.core.operator_identity import identity_from_callable


@dataclass(frozen=True)
class ViewDescriptor:
    name: str
    storage_id: str
    dtype: str
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    storage_offset: int


@dataclass(frozen=True)
class OperationEffect:
    operator: str
    schema_digest: str | None
    reads: tuple[str, ...]
    writes: tuple[str, ...]
    returned_views: tuple[ViewDescriptor, ...]


@dataclass
class EffectTrace:
    program_identity: str
    guard_identity: str
    expected_versions: dict[str, int]
    input_views: tuple[ViewDescriptor, ...]
    output_views: tuple[ViewDescriptor, ...]
    reads: tuple[str, ...]
    writes: tuple[str, ...]
    changed_storages: tuple[str, ...]
    operations: tuple[OperationEffect, ...]
    unknown_reasons: tuple[str, ...]
    randomness_policy: str
    output: Any = None
    before_storage_digests: dict[str, str] = field(default_factory=dict)
    after_storage_digests: dict[str, str] = field(default_factory=dict)

    @property
    def is_unknown(self) -> bool:
        return bool(self.unknown_reasons) or self.randomness_policy == "unknown"

    def as_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result.pop("output", None)
        return result


@dataclass(frozen=True)
class CompatibilityDecision:
    code: str
    reasons: tuple[str, ...]


class TraceInvariantError(RuntimeError):
    """A trace contradicts the storage/effect evidence it records."""


@dataclass(frozen=True)
class PublicationResult:
    status: str
    versions: dict[str, int]
    receipts: dict[str, dict[str, Any]]


def _tensor_leaves(value: Any) -> list[torch.Tensor]:
    leaves, _ = pytree.tree_flatten(value)
    return [leaf for leaf in leaves if torch.is_tensor(leaf)]


def _storage_token(tensor: torch.Tensor) -> int:
    return int(tensor.untyped_storage()._cdata)


def _program_digest(program: Callable[..., Any]) -> str:
    try:
        source = inspect.getsource(program)
    except (OSError, TypeError):
        source = repr(program)
    material = f"{program.__module__}:{program.__qualname__}\n{source}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _snapshot(
    tensors: Mapping[str, torch.Tensor],
    token_to_logical: Mapping[int, str],
    *,
    label: str,
) -> tuple[tuple[ViewDescriptor, ...], dict[str, str]]:
    if not tensors:
        return (), {}
    bundle = build_continuation(
        session_id="h-seb-local",
        continuation_id=label,
        tensors=tensors,
    )
    bundle_storage_digest = {
        entry["storage_id"]: str(entry["sha256"]) for entry in bundle.storages
    }
    views: list[ViewDescriptor] = []
    logical_digests: dict[str, str] = {}
    for entry in bundle.tensors:
        tensor = tensors[str(entry["name"])]
        logical = token_to_logical[_storage_token(tensor)]
        views.append(
            ViewDescriptor(
                name=str(entry["name"]),
                storage_id=logical,
                dtype=str(entry["dtype"]),
                shape=tuple(int(v) for v in entry["shape"]),
                stride=tuple(int(v) for v in entry["stride"]),
                storage_offset=int(entry["storage_offset"]),
            )
        )
        logical_digests[logical] = bundle_storage_digest[str(entry["storage_id"])]
    return tuple(views), logical_digests


def _schema_argument_values(schema: Any, args: Sequence[Any], kwargs: Mapping[str, Any]):
    positional = iter(args)
    for argument in schema.arguments:
        if argument.name in kwargs:
            value = kwargs[argument.name]
        elif not argument.kwarg_only:
            try:
                value = next(positional)
            except StopIteration:
                continue
        else:
            continue
        yield argument, value


class _EffectMode(TorchDispatchMode):
    def __init__(self, token_to_logical: dict[int, str]):
        super().__init__()
        self.token_to_logical = token_to_logical
        self.next_temporary = 0
        self.operations: list[OperationEffect] = []
        self.unknown: list[str] = []
        self.randomness_seen = False

    def _logical(self, tensor: torch.Tensor) -> str:
        token = _storage_token(tensor)
        logical = self.token_to_logical.get(token)
        if logical is None:
            logical = f"temporary:{self.next_temporary}"
            self.next_temporary += 1
            self.token_to_logical[token] = logical
        return logical

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        del types
        kwargs = kwargs or {}
        identity = identity_from_callable(func)
        if identity is None or not hasattr(func, "_schema"):
            self.unknown.append(f"non_exact_operator:{func!r}")
            return func(*args, **kwargs)

        schema = func._schema
        input_tensors = _tensor_leaves((args, kwargs))
        reads = {self._logical(tensor) for tensor in input_tensors}
        writes: set[str] = set()
        for argument, value in _schema_argument_values(schema, args, kwargs):
            alias = argument.alias_info
            if alias is not None and bool(alias.is_write):
                writes.update(self._logical(tensor) for tensor in _tensor_leaves(value))

        name = identity.qualified_name
        if any(
            marker in identity.name
            for marker in ("rand", "normal", "bernoulli", "multinomial", "dropout")
        ):
            self.randomness_seen = True

        result = func(*args, **kwargs)
        returned: list[ViewDescriptor] = []
        for index, tensor in enumerate(_tensor_leaves(result)):
            returned.append(
                ViewDescriptor(
                    name=f"return.{index}",
                    storage_id=self._logical(tensor),
                    dtype=str(tensor.dtype),
                    shape=tuple(tensor.shape),
                    stride=tuple(tensor.stride()),
                    storage_offset=int(tensor.storage_offset()),
                )
            )

        self.operations.append(
            OperationEffect(
                operator=name,
                schema_digest=identity.schema_digest,
                reads=tuple(sorted(reads)),
                writes=tuple(sorted(writes)),
                returned_views=tuple(returned),
            )
        )
        return result


def trace_program(
    program: Callable[..., Any],
    args: Sequence[Any],
    *,
    named_tensor_inputs: Mapping[str, torch.Tensor],
    expected_versions: Mapping[str, int],
    logical_storage_ids: Mapping[str, str] | None = None,
    guard_identity: str = "default",
    registered: bool = True,
    randomness_policy: str = "error",
) -> EffectTrace:
    """Execute and trace one registered tensor program.

    ``named_tensor_inputs`` must name authoritative roots, including tensors that a
    program may mutate.  Distinct names that alias one storage must be assigned the
    same explicit logical ID.  An unregistered program returns ``Unknown`` without
    execution, which is the v1 boundary for opaque Python effects.
    """

    program_identity = _program_digest(program)
    logical_storage_ids = dict(logical_storage_ids or {})
    token_to_logical: dict[int, str] = {}
    for name, tensor in sorted(named_tensor_inputs.items()):
        token = _storage_token(tensor)
        proposed = logical_storage_ids.get(name, f"input:{name}")
        prior = token_to_logical.get(token)
        if prior is not None and prior != proposed:
            raise ValueError(
                f"aliased input roots {prior!r} and {proposed!r} declare different storage IDs"
            )
        token_to_logical[token] = proposed

    before_views, before_digests = _snapshot(
        named_tensor_inputs, token_to_logical, label="before"
    )
    if not registered:
        return EffectTrace(
            program_identity=program_identity,
            guard_identity=guard_identity,
            expected_versions=dict(expected_versions),
            input_views=before_views,
            output_views=(),
            reads=(),
            writes=(),
            changed_storages=(),
            operations=(),
            unknown_reasons=("unregistered_or_opaque_program",),
            randomness_policy=randomness_policy,
            before_storage_digests=before_digests,
            after_storage_digests=before_digests,
        )

    mode = _EffectMode(token_to_logical)
    with mode:
        output = program(*args)

    named_outputs = {
        f"output.{index}": tensor for index, tensor in enumerate(_tensor_leaves(output))
    }
    after_roots = dict(named_tensor_inputs)
    after_roots.update(named_outputs)
    output_views_all, after_digests_all = _snapshot(
        after_roots, token_to_logical, label="after"
    )
    output_views = tuple(view for view in output_views_all if view.name.startswith("output."))
    after_input_digests = {
        storage_id: after_digests_all[storage_id]
        for storage_id in before_digests
        if storage_id in after_digests_all
    }
    changed = tuple(
        sorted(
            storage_id
            for storage_id, digest in before_digests.items()
            if after_input_digests.get(storage_id) != digest
        )
    )
    # Compatibility is a boundary decision over authoritative state. Temporary
    # names are trace-local (and therefore intentionally repeat across requests);
    # treating them as durable IDs would manufacture false cross-request conflicts.
    # They remain visible in each OperationEffect for audit and future allocation
    # accounting, while the summary is restricted to caller-versioned storages.
    authoritative = set(expected_versions)
    reads = tuple(
        sorted({item for op in mode.operations for item in op.reads if item in authoritative})
    )
    writes = tuple(
        sorted({item for op in mode.operations for item in op.writes if item in authoritative})
    )
    unknown = list(mode.unknown)
    if any(storage not in writes for storage in changed):
        unknown.append("runtime_changed_storage_missing_schema_write")
    policy = "unknown" if mode.randomness_seen and randomness_policy == "error" else randomness_policy
    if mode.randomness_seen and randomness_policy == "error":
        unknown.append("randomness_without_per_lane_identity")

    return EffectTrace(
        program_identity=program_identity,
        guard_identity=guard_identity,
        expected_versions=dict(expected_versions),
        input_views=before_views,
        output_views=output_views,
        reads=reads,
        writes=writes,
        changed_storages=changed,
        operations=tuple(mode.operations),
        unknown_reasons=tuple(sorted(set(unknown))),
        randomness_policy=policy,
        output=output,
        before_storage_digests=before_digests,
        after_storage_digests=after_input_digests,
    )


def classify_compatibility(
    left: EffectTrace,
    right: EffectTrace,
    *,
    current_versions: Mapping[str, int],
) -> CompatibilityDecision:
    """Apply the frozen whole-storage H-SEB compatibility rule."""

    if left.is_unknown or right.is_unknown:
        reasons = tuple(sorted(set(left.unknown_reasons + right.unknown_reasons)))
        return CompatibilityDecision("UNKNOWN_EFFECT", reasons or ("unknown",))
    stale: list[str] = []
    for trace in (left, right):
        for storage_id, expected in trace.expected_versions.items():
            if current_versions.get(storage_id) != expected:
                stale.append(storage_id)
    if stale:
        return CompatibilityDecision("STALE_VERSION", tuple(sorted(set(stale))))

    left_reads, right_reads = set(left.reads), set(right.reads)
    left_writes, right_writes = set(left.writes), set(right.writes)
    ww = left_writes & right_writes
    if ww:
        return CompatibilityDecision("CONFLICT_WRITE_WRITE", tuple(sorted(ww)))
    rw = (left_writes & right_reads) | (right_writes & left_reads)
    if rw:
        return CompatibilityDecision("CONFLICT_READ_WRITE", tuple(sorted(rw)))
    if (
        left.program_identity != right.program_identity
        or left.guard_identity != right.guard_identity
    ):
        return CompatibilityDecision(
            "DIFFERENT_PROGRAM_OR_GUARD", ("program_or_guard_identity_mismatch",)
        )
    if left_writes or right_writes:
        return CompatibilityDecision("COMPATIBLE_DISJOINT_WRITES", ())
    return CompatibilityDecision("COMPATIBLE_PURE", ())


def classify_program_guard_only(left: EffectTrace, right: EffectTrace) -> CompatibilityDecision:
    """Ablation that ignores storage, versions, effects and randomness."""

    if (
        left.program_identity != right.program_identity
        or left.guard_identity != right.guard_identity
    ):
        return CompatibilityDecision(
            "DIFFERENT_PROGRAM_OR_GUARD", ("program_or_guard_identity_mismatch",)
        )
    return CompatibilityDecision("COMPATIBLE_PROGRAM_GUARD_ONLY", ())


def validate_trace(
    trace: EffectTrace,
    *,
    required_output_storage: Mapping[str, str] | None = None,
) -> None:
    """Check generic and program-specific evidence invariants.

    ``required_output_storage`` is the frozen native alias oracle for a selected
    program such as P2.  It is deliberately an oracle input rather than an inferred
    fact: schema evidence cannot by itself prove a custom implementation obeyed its
    declared alias contract.
    """

    for operation in trace.operations:
        tail = operation.operator.split("::", 1)[-1]
        if "." not in tail or not operation.schema_digest:
            raise TraceInvariantError(
                f"operation lacks exact overload/schema identity: {operation.operator}"
            )
    missing_writes = set(trace.changed_storages) - set(trace.writes)
    if missing_writes:
        raise TraceInvariantError(
            f"runtime-changed storage absent from write effect: {sorted(missing_writes)}"
        )
    by_name = {view.name: view for view in trace.output_views}
    for name, storage_id in (required_output_storage or {}).items():
        actual = by_name.get(name)
        if actual is None:
            raise TraceInvariantError(f"required output view {name!r} is absent")
        if actual.storage_id != storage_id:
            raise TraceInvariantError(
                f"output {name!r} aliases {actual.storage_id!r}, expected {storage_id!r}"
            )


def publish_effect_batch(
    lanes: Sequence[tuple[str, EffectTrace]],
    *,
    current_versions: Mapping[str, int],
    execution_succeeded: bool,
) -> PublicationResult:
    """Publish disjoint lane effects, or conservatively publish nothing.

    V1 chooses abort-all for a vectorized execution error because stock ``vmap``
    does not provide per-lane exception isolation.  This is publication isolation,
    not a claim that unaffected compute lanes can be recovered.
    """

    versions = dict(current_versions)
    if not execution_succeeded:
        return PublicationResult("ABORTED_EXECUTION", versions, {})

    for _, trace in lanes:
        if trace.is_unknown:
            return PublicationResult("REFUSED_UNKNOWN", versions, {})
        for storage_id, expected in trace.expected_versions.items():
            if versions.get(storage_id) != expected:
                return PublicationResult("REFUSED_STALE", dict(current_versions), {})

    for left_index, (_, left) in enumerate(lanes):
        for _, right in lanes[left_index + 1 :]:
            decision = classify_compatibility(
                left, right, current_versions=current_versions
            )
            if not decision.code.startswith("COMPATIBLE_"):
                return PublicationResult(
                    f"REFUSED_{decision.code}", dict(current_versions), {}
                )

    receipts: dict[str, dict[str, Any]] = {}
    for request_id, trace in lanes:
        before = {storage_id: versions[storage_id] for storage_id in trace.writes}
        for storage_id in trace.writes:
            versions[storage_id] += 1
        after = {storage_id: versions[storage_id] for storage_id in trace.writes}
        material = {
            "request_id": request_id,
            "program_identity": trace.program_identity,
            "guard_identity": trace.guard_identity,
            "expected_versions": trace.expected_versions,
            "before_storage_digests": trace.before_storage_digests,
        }
        digest = hashlib.sha256(
            json.dumps(material, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        receipts[request_id] = {
            "request_digest": digest,
            "versions_before": before,
            "versions_after": after,
        }
    return PublicationResult("PUBLISHED", versions, receipts)
