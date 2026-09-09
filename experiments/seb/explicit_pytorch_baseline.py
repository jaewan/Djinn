"""Strong explicit PyTorch transform baseline for H-SEB.

The baseline gets the mechanism a competent PyTorch/Ray composition would use:
state is explicit, mutations are functionalized, and ``vmap`` lifts the unchanged
program over request lanes.  Ray is deliberately absent here because it changes
placement, not alias or mutation semantics.  A surviving executor can be wrapped in
the existing programmable actor later without changing this code.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import torch
from torch.utils import _pytree as pytree


@dataclass
class ExplicitBatchResult:
    status: str
    outputs: Any = None
    batched_inputs: tuple[Any, ...] = ()
    error_type: str | None = None
    error_message: str | None = None


@dataclass(frozen=True)
class ExplicitEffectDeclaration:
    """Manually supplied contract available to the strongest explicit baseline."""

    program: str
    guard: str
    reads: frozenset[str]
    writes: frozenset[str]
    versions: Mapping[str, int]
    unknown: bool = False
    randomness_identity: str | None = "none"


def explicit_manual_decision(
    left: ExplicitEffectDeclaration,
    right: ExplicitEffectDeclaration,
    current_versions: Mapping[str, int],
) -> str:
    """Classify two explicit contracts without consulting a derived trace."""

    if left.randomness_identity is None or right.randomness_identity is None:
        return "UNKNOWN_RANDOMNESS"
    if left.unknown or right.unknown:
        return "UNKNOWN_EFFECT"
    for declaration in (left, right):
        if any(
            current_versions.get(storage) != expected
            for storage, expected in declaration.versions.items()
        ):
            return "STALE_VERSION"
    if left.writes & right.writes:
        return "CONFLICT_WRITE_WRITE"
    if (left.writes & right.reads) or (right.writes & left.reads):
        return "CONFLICT_READ_WRITE"
    if left.program != right.program or left.guard != right.guard:
        return "DIFFERENT_PROGRAM_OR_GUARD"
    if left.writes or right.writes:
        return "COMPATIBLE_DISJOINT_WRITES"
    return "COMPATIBLE_PURE"


def _stack_argument(values: Sequence[Any]) -> tuple[Any, int | None]:
    first = values[0]
    if torch.is_tensor(first):
        if not all(torch.is_tensor(value) for value in values):
            raise TypeError("one argument position mixes tensors and non-tensors")
        return torch.stack([value.clone() for value in values]), 0
    if not all(value == first for value in values):
        raise ValueError("non-tensor arguments differ and require separate guard buckets")
    return first, None


def explicit_functionalize_vmap(
    program: Callable[..., Any],
    lane_args: Sequence[Sequence[Any]],
    *,
    remove: str = "mutations",
    randomness: str = "error",
) -> ExplicitBatchResult:
    """Run one unchanged program over explicit request lanes.

    Tensor arguments are stacked at dimension zero.  Non-tensor arguments must be
    identical, which makes a differing P4 repetition count a different guard bucket
    rather than silently choosing one lane's control flow.  The returned
    ``batched_inputs`` are intentional: functionalization may fix input mutations
    back into those tensors, and H-SEB must inspect that state separately from the
    returned values and alias topology.
    """

    if len(lane_args) < 2:
        raise ValueError("the batching baseline requires at least two lanes")
    width = len(lane_args[0])
    if any(len(args) != width for args in lane_args):
        raise ValueError("all lanes must have the same argument arity")

    batched: list[Any] = []
    in_dims: list[int | None] = []
    for position in range(width):
        value, dim = _stack_argument([args[position] for args in lane_args])
        batched.append(value)
        in_dims.append(dim)

    transformed = torch.func.functionalize(program, remove=remove)
    vectorized = torch.vmap(
        transformed,
        in_dims=tuple(in_dims),
        randomness=randomness,
    )
    try:
        outputs = vectorized(*batched)
    except Exception as exc:  # result data; never reinterpret as correctness
        message = str(exc)
        status = (
            "UNSUPPORTED_TRANSFORM"
            if "vmap" in message or "dynamic shape" in message
            else "EXECUTION_ERROR"
        )
        return ExplicitBatchResult(
            status=status,
            batched_inputs=tuple(batched),
            error_type=type(exc).__name__,
            error_message=message,
        )
    return ExplicitBatchResult(
        status="EXECUTED",
        outputs=outputs,
        batched_inputs=tuple(batched),
    )


def lane(value: Any, index: int) -> Any:
    """Extract one output lane without inventing structure-specific logic."""

    return pytree.tree_map(
        lambda item: item[index] if torch.is_tensor(item) else item,
        value,
    )


def tensor_topology(value: Any) -> list[dict[str, Any]]:
    """Describe tensor leaves and their alias partition for differential checks."""

    leaves, _ = pytree.tree_flatten(value)
    storage_ids: dict[int, int] = {}
    out: list[dict[str, Any]] = []
    for item in leaves:
        if not torch.is_tensor(item):
            continue
        token = int(item.untyped_storage()._cdata)
        group = storage_ids.setdefault(token, len(storage_ids))
        out.append(
            {
                "alias_group": group,
                "shape": list(item.shape),
                "stride": list(item.stride()),
                "storage_offset": int(item.storage_offset()),
                "dtype": str(item.dtype),
                "device": str(item.device),
            }
        )
    return out


def scatter_and_rebind_lane(
    result: ExplicitBatchResult,
    trace: Any,
    lane_index: int,
    *,
    authoritative_arg_positions: dict[str, int],
) -> Any:
    """Scatter updated state and reconstruct output aliases from view recipes.

    Functionalization is allowed to compute with replacement buffers.  External
    PyTorch semantics are restored by copying each authoritative lane into a private
    backing storage and rebuilding returned views from the independently observed
    ``(shape, stride, offset)`` recipe.  This gives the strongest explicit baseline
    the same information H-SEB proposes to automate.

    V1 accepts only a full, zero-offset authoritative root at each supplied argument
    position.  General aliased input roots require a storage graph and correctly
    remain outside this helper rather than being flattened silently.
    """

    if result.status != "EXECUTED":
        raise ValueError(f"cannot scatter a baseline result with status {result.status}")

    backing: dict[str, torch.Tensor] = {}
    input_views = {view.storage_id: view for view in trace.input_views}
    for storage_id, position in authoritative_arg_positions.items():
        descriptor = input_views.get(storage_id)
        if descriptor is None:
            raise ValueError(f"no input view describes authoritative storage {storage_id!r}")
        lane_source = result.batched_inputs[position][lane_index]
        # A lane view still points into the allocation shared by every stacked
        # lane.  Clone first, then validate the private authoritative root; using
        # the lane view's storage size here would reject every real batch.
        source = lane_source.clone(memory_format=torch.preserve_format)
        if (
            descriptor.storage_offset != 0
            or source.storage_offset() != 0
            or source.numel() * source.element_size()
            != source.untyped_storage().nbytes()
        ):
            raise ValueError(
                f"authoritative storage {storage_id!r} is not a full zero-offset root"
            )
        backing[storage_id] = source

    raw_leaves, spec = pytree.tree_flatten(result.outputs)
    if len(raw_leaves) != len(trace.output_views):
        raise ValueError("trace/output leaf count mismatch during lane rebind")
    rebuilt: list[Any] = []
    for raw, descriptor in zip(raw_leaves, trace.output_views):
        if not torch.is_tensor(raw):
            rebuilt.append(raw)
            continue
        owner = backing.get(descriptor.storage_id)
        if owner is None:
            rebuilt.append(raw[lane_index].clone(memory_format=torch.preserve_format))
            continue
        dtype_name = descriptor.dtype.removeprefix("torch.")
        dtype = getattr(torch, dtype_name, None)
        if dtype is None:
            raise ValueError(f"cannot resolve dtype {descriptor.dtype!r}")
        view = torch.empty(0, dtype=dtype, device=owner.device)
        view.set_(
            owner.untyped_storage(),
            descriptor.storage_offset,
            descriptor.shape,
            descriptor.stride,
        )
        rebuilt.append(view)
    return pytree.tree_unflatten(rebuilt, spec)
