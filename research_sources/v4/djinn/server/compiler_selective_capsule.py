"""Paired-export compiler authority with one R and two private D versions.

This is the deliberately narrow v2.1 mechanism.  It never executes a resident
``nn.Module`` after certification: a decomposed ExportedProgram authorizes the
writable set, while its paired raw strict-export graph preserves native forward
numerics. A registered functional optimizer supplies parameter mutations.
"""

from __future__ import annotations

import copy
import operator
import threading
import uuid
from dataclasses import asdict, dataclass, replace
from typing import Any, Mapping, Sequence

import torch
from torch.export.graph_signature import InputKind, OutputKind
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils import _pytree as pytree

from djinn.server.guarded_semantic_capsule import (
    CapsuleGuardMismatch,
    GuardedCapsuleError,
    _canonical_digest,
    _clone_output_tree,
    _clone_persistent,
    _code_digest,
    _module_structure,
    _storage_token,
    _tree_content_digest,
    _tree_guard,
    runtime_identity,
)


class SelectiveCertificationError(GuardedCapsuleError):
    pass


class SelectiveExecutionError(GuardedCapsuleError):
    pass


@dataclass(frozen=True)
class _LineagePin:
    """Object-identity fence after a successful full lineage digest.

    Steady admits check this instead of reprinting paired FX graphs. Swap or
    mutate the pin inputs and admit falls through to ``_validate_lineage``.
    """

    graph_object_ids: tuple[int, int]
    lineage_token: str
    identity_digest: str
    lineage_digest: str
    loss_digest: str
    optimizer_digest: str
    guard_digest: str
    runtime_digest: str
    loss_impl_digest: str
    optimizer_impl_digest: str
    guard_id: int
    loss_fn_id: int
    optimizer_id: int


@dataclass(frozen=True)
class FunctionalSGD:
    learning_rate: float

    def __post_init__(self):
        if (
            isinstance(self.learning_rate, bool)
            or not isinstance(self.learning_rate, (int, float))
            or self.learning_rate <= 0
        ):
            raise ValueError("learning_rate must be positive")

    @property
    def identity(self) -> str:
        return _canonical_digest({
            "kind": "functional_sgd/v1", "learning_rate": float(self.learning_rate),
            "optimizer_state": "empty",
        })

    def apply(self, parameter: torch.Tensor, gradient: torch.Tensor) -> torch.Tensor:
        return parameter - float(self.learning_rate) * gradient


@dataclass(frozen=True)
class FunctionalCrossEntropy:
    """Registered pure loss; arbitrary Python loss callbacks are not admitted."""

    @property
    def identity(self) -> str:
        return _canonical_digest({
            "kind": "functional_cross_entropy/v1", "reduction": "mean",
        })

    def __call__(self, output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if not torch.is_tensor(output):
            raise SelectiveExecutionError("cross entropy requires one tensor output")
        return torch.nn.functional.cross_entropy(output, target, reduction="mean")


@dataclass(frozen=True)
class SelectiveCertificate:
    program_digest: str
    runtime_digest: str
    guard_digest: str
    initial_state_digest: str
    topology_digest: str
    graph_digest: str
    signature_digest: str
    authority_graph_digest: str
    authority_signature_digest: str
    lineage_digest: str
    loss_digest: str
    optimizer_digest: str
    loss_impl_digest: str
    optimizer_impl_digest: str
    mutation_targets: tuple[str, ...]
    mutation_witness: str
    trainable_targets: tuple[str, ...]
    d_groups: tuple[int, ...]
    r_groups: tuple[int, ...]
    identity_digest: str


@dataclass(frozen=True)
class SelectiveReceipt:
    request_id: str
    request_digest: str
    certificate_digest: str
    mode: str
    versions_before: Mapping[str, int]
    versions_after: Mapping[str, int]
    d_bytes: int
    r_bytes: int
    physical_state_bytes: int
    replayed: bool = False


def _public_receipt(receipt: SelectiveReceipt, *, replayed: bool | None = None):
    return replace(
        receipt,
        versions_before=dict(receipt.versions_before),
        versions_after=dict(receipt.versions_after),
        replayed=receipt.replayed if replayed is None else replayed,
    )


def _state_items(module: torch.nn.Module) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    state: dict[str, torch.Tensor] = {}
    kinds: dict[str, str] = {}
    for name, tensor in module.named_parameters(remove_duplicate=False):
        if name in state and state[name] is not tensor:
            raise SelectiveCertificationError(f"duplicate state name {name}")
        state[name], kinds[name] = tensor, "parameter"
    for name, tensor in module.named_buffers(remove_duplicate=False):
        if name in state:
            raise SelectiveCertificationError(f"parameter/buffer name collision {name}")
        state[name], kinds[name] = tensor, "buffer"
    if not state:
        raise SelectiveCertificationError("selective state cannot be empty")
    return state, kinds


def _reject_unsupported_state(module: torch.nn.Module, state: Mapping[str, torch.Tensor]) -> None:
    import torch.nn.utils.parametrize as parametrize

    if any(parametrize.is_parametrized(child) for child in module.modules()):
        raise SelectiveCertificationError("parametrized modules are not admitted")
    for name, tensor in state.items():
        if isinstance(tensor, torch.nn.parameter.UninitializedParameter):
            raise SelectiveCertificationError(f"lazy state is not admitted: {name}")
        if type(tensor) not in (torch.Tensor, torch.nn.Parameter):
            raise SelectiveCertificationError(f"tensor subclasses are not admitted: {name}")
        if tensor.layout is not torch.strided or tensor.is_quantized:
            raise SelectiveCertificationError(f"sparse/quantized state is not admitted: {name}")
        if tensor.is_conj() or tensor.is_neg():
            raise SelectiveCertificationError(f"conjugate/negative state is not admitted: {name}")


def _topology(state: Mapping[str, torch.Tensor], kinds: Mapping[str, str]):
    groups: dict[tuple[str, int], int] = {}
    rows = []
    name_to_group = {}
    for name in sorted(state):
        tensor = state[name]
        token = (str(tensor.device), _storage_token(tensor))
        group = groups.setdefault(token, len(groups))
        name_to_group[name] = group
        rows.append((
            name, kinds[name], group, str(tensor.dtype), tuple(tensor.shape),
            tuple(tensor.stride()), int(tensor.storage_offset()),
            int(tensor.untyped_storage().nbytes()), str(tensor.device),
            bool(tensor.requires_grad), str(tensor.layout),
        ))
    return tuple(rows), name_to_group


def _group_bytes(state: Mapping[str, torch.Tensor], name_to_group: Mapping[str, int]):
    result = {}
    for name, group in name_to_group.items():
        result.setdefault(group, int(state[name].untyped_storage().nbytes()))
    return result


def _alias_partition(name_to_group: Mapping[str, int]) -> tuple[tuple[str, ...], ...]:
    groups: dict[int, list[str]] = {}
    for name, group in name_to_group.items():
        groups.setdefault(group, []).append(name)
    return tuple(sorted(tuple(sorted(names)) for names in groups.values()))


def _replace_owned_state(
    module: torch.nn.Module, state: Mapping[str, torch.Tensor],
    kinds: Mapping[str, str],
) -> None:
    """Install an alias-faithful private clone into an already copied module."""
    cloned = _clone_persistent(state)
    for name in sorted(cloned):
        path, leaf = name.rsplit(".", 1) if "." in name else ("", name)
        parent: Any = module
        for component in path.split(".") if path else ():
            parent = getattr(parent, component)
        value = cloned[name]
        if kinds[name] == "parameter":
            value = torch.nn.Parameter(value, requires_grad=state[name].requires_grad)
        setattr(parent, leaf, value)


def _signature_material(signature) -> dict[str, Any]:
    return {
        "inputs": [(spec.kind.name, str(spec.arg), spec.target) for spec in signature.input_specs],
        "outputs": [(spec.kind.name, str(spec.arg), spec.target) for spec in signature.output_specs],
    }


def _graph_material(graph_module: torch.fx.GraphModule) -> dict[str, str]:
    return {"code": graph_module.code, "graph": str(graph_module.graph)}


def _mutation_targets(signature, authoritative_buffers: set[str]) -> tuple[str, ...]:
    targets = []
    for spec in signature.output_specs:
        if spec.kind is OutputKind.BUFFER_MUTATION:
            if not isinstance(spec.target, str) or spec.target not in authoritative_buffers:
                raise SelectiveCertificationError(
                    f"unknown buffer mutation target {spec.target!r}"
                )
            targets.append(spec.target)
        elif spec.kind is not OutputKind.USER_OUTPUT:
            raise SelectiveCertificationError(f"unsupported output kind {spec.kind}")
    if len(targets) != len(set(targets)):
        raise SelectiveCertificationError("duplicate buffer mutation output")
    return tuple(targets)


def _validate_paired_signatures(raw_signature, authority_signature) -> None:
    lifted_kinds = (InputKind.PARAMETER, InputKind.BUFFER)

    def lifted(signature):
        return sorted(
            (spec.kind.name, spec.target)
            for spec in signature.input_specs if spec.kind in lifted_kinds
        )

    def users(signature):
        return [
            (str(spec.arg), spec.target)
            for spec in signature.input_specs if spec.kind is InputKind.USER_INPUT
        ]

    if lifted(raw_signature) != lifted(authority_signature):
        raise SelectiveCertificationError(
            "raw/decomposed lifted parameter-buffer correspondence changed"
        )
    if users(raw_signature) != users(authority_signature):
        raise SelectiveCertificationError(
            "raw/decomposed user-input correspondence changed"
        )


def _validate_functional_graph(graph_module: torch.fx.GraphModule) -> None:
    for node in graph_module.graph.nodes:
        if node.op in ("placeholder", "output"):
            continue
        if node.op != "call_function":
            raise SelectiveCertificationError(
                f"non-functional graph node is not admitted: {node.op} {node.target!r}"
            )
        target = node.target
        if target is operator.getitem:
            continue
        schema = getattr(target, "_schema", None)
        if schema is None or getattr(target, "namespace", None) != "aten":
            raise SelectiveCertificationError(f"custom/non-ATen graph target {target!r}")
        if any(
            argument.alias_info is not None and bool(argument.alias_info.is_write)
            for argument in schema.arguments
        ):
            raise SelectiveCertificationError(f"mutating graph target {target}")
        if torch.Tag.nondeterministic_seeded in getattr(target, "tags", ()):
            raise SelectiveCertificationError(f"seeded graph target {target}")


def _validate_raw_graph(graph_module: torch.fx.GraphModule) -> None:
    for node in graph_module.graph.nodes:
        if node.op in ("placeholder", "output"):
            continue
        if node.op != "call_function":
            raise SelectiveCertificationError(
                f"non-functional raw graph node is not admitted: {node.op} {node.target!r}"
            )
        if node.target is operator.getitem:
            continue
        if (
            getattr(node.target, "_schema", None) is None
            or getattr(node.target, "namespace", None) != "aten"
        ):
            raise SelectiveCertificationError(
                f"custom/non-ATen raw graph target {node.target!r}"
            )
        if torch.Tag.nondeterministic_seeded in getattr(node.target, "tags", ()):
            raise SelectiveCertificationError(f"seeded raw graph target {node.target}")


class _ReadOnlyStorageBarrier(TorchDispatchMode):
    """Refuse schema-declared writes to shared R or request inputs."""

    def __init__(self, read_only_tokens: set[tuple[str, int]]) -> None:
        super().__init__()
        self._read_only_tokens = read_only_tokens

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        del types
        kwargs = kwargs or {}
        schema = getattr(func, "_schema", None)
        if schema is None:
            raise SelectiveCertificationError(f"operator without schema {func}")
        for index, argument in enumerate(schema.arguments):
            alias = argument.alias_info
            if alias is None or not bool(alias.is_write):
                continue
            if index < len(args):
                value = args[index]
            elif argument.name in kwargs:
                value = kwargs[argument.name]
            else:
                continue
            for tensor in pytree.tree_leaves(value):
                if (
                    torch.is_tensor(tensor)
                    and (str(tensor.device), _storage_token(tensor))
                    in self._read_only_tokens
                ):
                    raise SelectiveCertificationError(
                        f"schema-visible write to protected storage by {func}"
                    )
        return func(*args, **kwargs)


def _certificate_material(certificate: SelectiveCertificate) -> dict[str, Any]:
    return {
        key: value for key, value in asdict(certificate).items()
        if key != "identity_digest"
    }


def _copy_storage_groups(
    source: Mapping[str, torch.Tensor], target: Mapping[str, torch.Tensor],
    groups: Mapping[str, int], selected: set[int],
) -> None:
    representatives = {}
    for name, group in groups.items():
        representatives.setdefault(group, name)
    with torch.no_grad():
        for group in selected:
            name = representatives[group]
            source_tensor, target_tensor = source[name], target[name]
            nbytes = int(source_tensor.untyped_storage().nbytes())
            source_bytes = torch.empty(
                0, dtype=torch.uint8, device=source_tensor.device,
            ).set_(source_tensor.untyped_storage(), 0, (nbytes,), (1,))
            target_bytes = torch.empty(
                0, dtype=torch.uint8, device=target_tensor.device,
            ).set_(target_tensor.untyped_storage(), 0, (nbytes,), (1,))
            target_bytes.copy_(source_bytes)


def _clone_unique_storages(
    values: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Alias-faithful clone by unique UntypedStorage, not a continuation round trip."""
    if not values:
        return {}
    device = next(iter(values.values())).device
    replicas: dict[int, torch.UntypedStorage] = {}
    result: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for name, tensor in values.items():
            if tensor.device != device:
                raise SelectiveCertificationError(
                    "cloned state must occupy one device"
                )
            token = _storage_token(tensor)
            if token not in replicas:
                nbytes = int(tensor.untyped_storage().nbytes())
                replica = torch.empty(nbytes, dtype=torch.uint8, device=device)
                replica.copy_(_storage_bytes(tensor))
                replicas[token] = replica.untyped_storage()
            cloned = torch.empty(0, dtype=tensor.dtype, device=device)
            cloned.set_(
                replicas[token],
                tensor.storage_offset(),
                tuple(tensor.shape),
                tuple(tensor.stride()),
            )
            if tensor.requires_grad:
                cloned.requires_grad_(True)
            result[name] = cloned
    return result


def _storage_representative_versions(
    tensors: Mapping[str, torch.Tensor],
    names: Sequence[str],
    groups: Mapping[str, int],
) -> dict[str, int]:
    representatives: dict[int, str] = {}
    for name in names:
        representatives.setdefault(groups[name], name)
    return {
        name: int(tensors[name]._version) for name in representatives.values()
    }


def _storage_bytes(tensor: torch.Tensor) -> torch.Tensor:
    nbytes = int(tensor.untyped_storage().nbytes())
    return torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(
        tensor.untyped_storage(), 0, (nbytes,), (1,),
    )


def _r_representative_names(
    names: Sequence[str], groups: Mapping[str, int],
) -> tuple[str, ...]:
    representatives: dict[int, str] = {}
    for name in names:
        representatives.setdefault(groups[name], name)
    return tuple(representatives.values())


def _snapshot_r_bytes(
    tensors: Mapping[str, torch.Tensor],
    names: Sequence[str],
    groups: Mapping[str, int],
) -> dict[str, torch.Tensor]:
    return {
        name: _storage_bytes(tensors[name]).detach().clone()
        for name in _r_representative_names(names, groups)
        if name in tensors
    }


def _r_bytes_match(
    tensors: Mapping[str, torch.Tensor],
    snapshot: Mapping[str, torch.Tensor],
    names: Sequence[str],
    groups: Mapping[str, int],
) -> bool:
    representatives = _r_representative_names(names, groups)
    if set(snapshot) != set(representatives):
        return False
    for name in representatives:
        if not torch.equal(_storage_bytes(tensors[name]), snapshot[name]):
            return False
    return True


def _restore_r_bytes(
    tensors: Mapping[str, torch.Tensor],
    snapshot: Mapping[str, torch.Tensor],
    names: Sequence[str],
    groups: Mapping[str, int],
) -> None:
    with torch.no_grad():
        for name in _r_representative_names(names, groups):
            if name in snapshot and name in tensors:
                _storage_bytes(tensors[name]).copy_(snapshot[name])


def _require_plain_tensors(inputs: Sequence[Any], target: Any) -> None:
    if any(type(value) is not torch.Tensor for value in inputs):
        raise SelectiveCertificationError("only plain Tensor inputs are admitted")
    if type(target) is not torch.Tensor:
        raise SelectiveCertificationError("only a plain Tensor target is admitted")


def _rpc_input_guard(guard: Any) -> Any:
    """Compare request identity after a SecureSerializer round trip.

    Transport reconstructs contiguous CPU copies, so stride, offset, backing
    extent and alias-group numbers are not request identity on the production
    path. dtype, shape, device, requires_grad and tree structure remain.
    """
    if isinstance(guard, list):
        return [_rpc_input_guard(item) for item in guard]
    if isinstance(guard, dict):
        return {
            key: _rpc_input_guard(value) for key, value in guard.items()
            if key not in {"stride", "storage_offset", "storage_nbytes", "alias_group"}
        }
    return guard


class CompilerSelectiveCapsule:
    """One compiler-certified functional program over explicit R/D state."""

    def __init__(
        self, *, module: torch.nn.Module, example_inputs: Sequence[torch.Tensor],
        example_target: torch.Tensor, loss_fn: FunctionalCrossEntropy,
        optimizer: FunctionalSGD, certified_no_external_effects: bool,
        certified_worker_owned_inputs: bool,
        inference_only: bool = False,
        max_replay_entries: int = 1024,
        max_replay_output_bytes: int = 256 * 1024 * 1024,
    ) -> None:
        if type(optimizer) is not FunctionalSGD:
            raise SelectiveCertificationError("only registered FunctionalSGD is admitted")
        if type(inference_only) is not bool:
            raise TypeError("inference_only must be bool")
        if type(loss_fn) is not FunctionalCrossEntropy:
            raise SelectiveCertificationError(
                "only registered FunctionalCrossEntropy is admitted"
            )
        if type(certified_no_external_effects) is not bool or not certified_no_external_effects:
            raise SelectiveCertificationError(
                "certified_no_external_effects=True is a required trusted premise"
            )
        if type(certified_worker_owned_inputs) is not bool or not certified_worker_owned_inputs:
            raise SelectiveCertificationError(
                "certified_worker_owned_inputs=True is a required trusted premise"
            )
        if max_replay_entries < 0 or max_replay_output_bytes < 0:
            raise ValueError("replay bounds must be non-negative")
        _require_plain_tensors(example_inputs, example_target)
        source_state, source_kinds = _state_items(module)
        _reject_unsupported_state(module, source_state)
        _, source_groups = _topology(source_state, source_kinds)
        owned = copy.deepcopy(module)
        _replace_owned_state(owned, source_state, source_kinds)
        state, kinds = _state_items(owned)
        _reject_unsupported_state(owned, state)
        topology, name_to_group = _topology(state, kinds)
        if (
            source_kinds != kinds
            or _alias_partition(source_groups) != _alias_partition(name_to_group)
        ):
            raise SelectiveCertificationError(
                "ownership clone changed state kinds or alias topology"
            )
        seed_digest = _tree_content_digest(state)
        trainable = tuple(sorted(
            name for name, tensor in state.items()
            if kinds[name] == "parameter" and tensor.requires_grad
        ))
        if not trainable:
            raise SelectiveCertificationError("functional optimizer has no trainable parameter")

        construction_cpu_rng = torch.get_rng_state().clone()
        construction_cuda_rng = (
            torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
        )
        try:
            raw = torch.export.export(owned, tuple(example_inputs), strict=True)
            decomposed = raw.run_decompositions({})
        finally:
            torch.set_rng_state(construction_cpu_rng)
            if construction_cuda_rng is not None:
                torch.cuda.set_rng_state_all(construction_cuda_rng)
        if _tree_content_digest(state) != seed_digest:
            raise SelectiveCertificationError(
                "export/decomposition changed authoritative seed state"
            )
        _validate_functional_graph(decomposed.graph_module)
        _validate_raw_graph(raw.graph_module)
        _validate_paired_signatures(raw.graph_signature, decomposed.graph_signature)
        mutation_targets = _mutation_targets(
            decomposed.graph_signature,
            {name for name, kind in kinds.items() if kind == "buffer"},
        )
        mutation_witness = "present" if mutation_targets else "absent"
        declared_d = set(mutation_targets) | set(trainable)
        d_groups = {name_to_group[name] for name in declared_d}
        direct_by_group: dict[int, list[str]] = {}
        for name in declared_d:
            direct_by_group.setdefault(name_to_group[name], []).append(name)
        ambiguous = {
            group: names for group, names in direct_by_group.items() if len(names) > 1
        }
        if ambiguous:
            raise SelectiveCertificationError(
                f"multiple direct updates to one aliased storage are not admitted: {ambiguous}"
            )
        # Alias closure is the only widening permitted.
        d_names = {name for name, group in name_to_group.items() if group in d_groups}
        r_groups = set(name_to_group.values()) - d_groups
        device = next(iter(state.values())).device
        runtime = runtime_identity(device)
        guard = _tree_guard((tuple(example_inputs), example_target))
        raw_graph_digest = _canonical_digest(_graph_material(raw.graph_module))
        raw_signature_digest = _canonical_digest({
            "signature": _signature_material(raw.graph_signature),
            "out_spec": repr(raw.call_spec.out_spec),
        })
        authority_graph_digest = _canonical_digest(
            _graph_material(decomposed.graph_module)
        )
        authority_signature_digest = _canonical_digest({
            "signature": _signature_material(decomposed.graph_signature),
            "out_spec": repr(decomposed.call_spec.out_spec),
        })
        lineage_token = _canonical_digest({
            "raw_graph": raw_graph_digest,
            "raw_signature": raw_signature_digest,
            "authority_graph": authority_graph_digest,
            "authority_signature": authority_signature_digest,
            "derivation": "raw.run_decompositions({})",
        })
        program_digest = _canonical_digest({
            "module": _module_structure(owned), "loss": loss_fn.identity,
            "optimizer": optimizer.identity,
            "execution_mode": "inference" if inference_only else "training",
        })
        provisional = SelectiveCertificate(
            program_digest=program_digest,
            runtime_digest=_canonical_digest(asdict(runtime)),
            guard_digest=_canonical_digest(guard),
            initial_state_digest=seed_digest,
            topology_digest=_canonical_digest(topology),
            graph_digest=raw_graph_digest,
            signature_digest=raw_signature_digest,
            authority_graph_digest=authority_graph_digest,
            authority_signature_digest=authority_signature_digest,
            lineage_digest=_canonical_digest({
                "token": lineage_token,
                "raw_graph": raw_graph_digest,
                "raw_signature": raw_signature_digest,
                "authority_graph": authority_graph_digest,
                "authority_signature": authority_signature_digest,
                "derivation": "raw.run_decompositions({})",
            }),
            loss_digest=loss_fn.identity, optimizer_digest=optimizer.identity,
            loss_impl_digest=_code_digest(FunctionalCrossEntropy.__call__),
            optimizer_impl_digest=_code_digest(FunctionalSGD.apply),
            mutation_targets=mutation_targets,
            mutation_witness=mutation_witness,
            trainable_targets=trainable,
            d_groups=tuple(sorted(d_groups)), r_groups=tuple(sorted(r_groups)),
            identity_digest="",
        )
        certificate = replace(
            provisional,
            identity_digest=_canonical_digest(_certificate_material(provisional)),
        )
        self._certificate = certificate
        self._runtime = runtime
        self._guard = guard
        self._topology = topology
        self._kinds = kinds
        self._name_to_group = name_to_group
        self._d_names, self._r_names = d_names, set(state) - d_names
        self._group_bytes = _group_bytes(state, name_to_group)
        self._graph_module = raw.graph_module
        self._signature = raw.graph_signature
        self._out_spec = raw.call_spec.out_spec
        self._authority_graph_module = decomposed.graph_module
        self._authority_signature = decomposed.graph_signature
        self._authority_out_spec = decomposed.call_spec.out_spec
        self._lineage_token = lineage_token
        self._graph_object_ids = (
            id(self._graph_module), id(self._authority_graph_module),
        )
        self._loss_fn = loss_fn
        self._optimizer = optimizer
        self.inference_only = inference_only
        self._full_slots = [_clone_persistent(state), _clone_persistent(state)]
        self._r_state: dict[str, torch.Tensor] | None = None
        self._d_slots: list[dict[str, torch.Tensor]] | None = None
        self._active = 0
        self._certified_published = False
        self._versions = {name: 0 for name in state}
        self._receipts: dict[str, tuple[str, SelectiveReceipt, Any]] = {}
        self._replay_bytes = 0
        self.max_replay_entries = int(max_replay_entries)
        self.max_replay_output_bytes = int(max_replay_output_bytes)
        self._lock = threading.RLock()
        self._certify_against_native(
            owned, tuple(example_inputs), example_target,
            construction_cpu_rng, construction_cuda_rng,
        )
        self._expected_slot_tokens = self._slot_tokens()
        self._lineage_pin: _LineagePin | None = None
        self.pin_lineage()
        # Ensure no stateful module/ExportedProgram retains a second R copy.
        del owned, raw, decomposed

    @property
    def certificate(self) -> SelectiveCertificate:
        return self._certificate

    @property
    def versions(self) -> Mapping[str, int]:
        return dict(self._versions)

    def _validate_lineage(self) -> None:
        expected = _canonical_digest(_certificate_material(self._certificate))
        if expected != self._certificate.identity_digest:
            raise SelectiveCertificationError("certificate content changed")
        witness = self._certificate.mutation_witness
        if witness not in {"present", "absent"}:
            raise SelectiveCertificationError("unknown mutation_witness")
        if (witness == "present") != bool(self._certificate.mutation_targets):
            raise SelectiveCertificationError("mutation_witness disagrees with mutation_targets")
        if _canonical_digest(asdict(runtime_identity(self._runtime.device))) != self._certificate.runtime_digest:
            raise SelectiveCertificationError("runtime identity changed")
        if self._loss_fn.identity != self._certificate.loss_digest:
            raise SelectiveCertificationError("loss identity changed")
        if self._optimizer.identity != self._certificate.optimizer_digest:
            raise SelectiveCertificationError("optimizer identity changed")
        if _code_digest(FunctionalCrossEntropy.__call__) != self._certificate.loss_impl_digest:
            raise SelectiveCertificationError("registered loss implementation changed")
        if _code_digest(FunctionalSGD.apply) != self._certificate.optimizer_impl_digest:
            raise SelectiveCertificationError("registered optimizer implementation changed")
        if _canonical_digest(self._guard) != self._certificate.guard_digest:
            raise SelectiveCertificationError("bound guard changed")
        if (id(self._graph_module), id(self._authority_graph_module)) != self._graph_object_ids:
            raise SelectiveCertificationError("paired graph object lineage changed")
        _validate_paired_signatures(self._signature, self._authority_signature)
        if (
            _canonical_digest(_graph_material(self._graph_module))
            != self._certificate.graph_digest
        ):
            raise SelectiveCertificationError("functional graph changed")
        if (
            _canonical_digest(_graph_material(self._authority_graph_module))
            != self._certificate.authority_graph_digest
        ):
            raise SelectiveCertificationError("authority graph changed")
        if _canonical_digest({
            "signature": _signature_material(self._signature),
            "out_spec": repr(self._out_spec),
        }) != self._certificate.signature_digest:
            raise SelectiveCertificationError("graph signature changed")
        if _canonical_digest({
            "signature": _signature_material(self._authority_signature),
            "out_spec": repr(self._authority_out_spec),
        }) != self._certificate.authority_signature_digest:
            raise SelectiveCertificationError("authority signature changed")
        lineage = _canonical_digest({
            "token": self._lineage_token,
            "raw_graph": self._certificate.graph_digest,
            "raw_signature": self._certificate.signature_digest,
            "authority_graph": self._certificate.authority_graph_digest,
            "authority_signature": self._certificate.authority_signature_digest,
            "derivation": "raw.run_decompositions({})",
        })
        if lineage != self._certificate.lineage_digest:
            raise SelectiveCertificationError("paired graph lineage changed")

    def pin_lineage(self) -> None:
        """Snapshot object identity after the caller has a valid lineage."""
        self._lineage_pin = _LineagePin(
            graph_object_ids=(
                id(self._graph_module), id(self._authority_graph_module),
            ),
            lineage_token=self._lineage_token,
            identity_digest=self._certificate.identity_digest,
            lineage_digest=self._certificate.lineage_digest,
            loss_digest=self._loss_fn.identity,
            optimizer_digest=self._optimizer.identity,
            guard_digest=_canonical_digest(self._guard),
            runtime_digest=self._certificate.runtime_digest,
            loss_impl_digest=self._certificate.loss_impl_digest,
            optimizer_impl_digest=self._certificate.optimizer_impl_digest,
            guard_id=id(self._guard),
            loss_fn_id=id(self._loss_fn),
            optimizer_id=id(self._optimizer),
        )

    def revalidate_and_pin_lineage(self) -> None:
        """Full digest (deploy/adopt); pins the cheap steady fence."""
        self._validate_lineage()
        self.pin_lineage()

    def _lineage_fence_holds(self) -> bool:
        pin = self._lineage_pin
        if pin is None:
            return False
        live_ids = (id(self._graph_module), id(self._authority_graph_module))
        return (
            live_ids == pin.graph_object_ids
            and live_ids == self._graph_object_ids
            and self._lineage_token == pin.lineage_token
            and id(self._guard) == pin.guard_id
            and id(self._loss_fn) == pin.loss_fn_id
            and id(self._optimizer) == pin.optimizer_id
            and self._certificate.identity_digest == pin.identity_digest
            and self._certificate.lineage_digest == pin.lineage_digest
            and self._certificate.runtime_digest == pin.runtime_digest
            and self._certificate.guard_digest == pin.guard_digest
            and self._certificate.loss_impl_digest == pin.loss_impl_digest
            and self._certificate.optimizer_impl_digest == pin.optimizer_impl_digest
            and self._loss_fn.identity == pin.loss_digest
            and self._optimizer.identity == pin.optimizer_digest
        )

    def _admit_lineage(self) -> None:
        if self._lineage_fence_holds():
            return
        self._validate_lineage()
        self.pin_lineage()

    def _validate_certificate(self) -> None:
        self._validate_lineage()
        if not self._owns_authoritative_slots():
            return
        topology, _ = _topology(self._state_for_slot(self._active), self._kinds)
        if _canonical_digest(topology) != self._certificate.topology_digest:
            raise SelectiveCertificationError("authoritative state topology changed")
        if self._slot_tokens() != self._expected_slot_tokens:
            raise SelectiveCertificationError("physical state storage identity changed")

    def _owns_authoritative_slots(self) -> bool:
        return self._full_slots is not None or (
            self._r_state is not None and self._d_slots is not None
        )

    def _slot_tokens(self) -> tuple[tuple[tuple[str, str, int], ...], ...]:
        rows = []
        for slot in (0, 1):
            state = self._state_for_slot(slot)
            rows.append(tuple(
                (name, str(state[name].device), _storage_token(state[name]))
                for name in sorted(state)
            ))
        return tuple(rows)

    def _state_for_slot(self, slot: int) -> dict[str, torch.Tensor]:
        if self._full_slots is not None:
            return self._full_slots[slot]
        assert self._r_state is not None and self._d_slots is not None
        return {**self._r_state, **self._d_slots[slot]}

    def _graph_args(self, state, inputs):
        user_leaves, _ = pytree.tree_flatten(tuple(inputs))
        user = iter(user_leaves)
        result = []
        for spec in self._signature.input_specs:
            if spec.kind in (InputKind.PARAMETER, InputKind.BUFFER):
                if not isinstance(spec.target, str) or spec.target not in state:
                    raise SelectiveExecutionError(f"missing lifted state {spec.target!r}")
                result.append(state[spec.target])
            elif spec.kind is InputKind.USER_INPUT:
                try:
                    result.append(next(user))
                except StopIteration as error:
                    raise SelectiveExecutionError("too few user input leaves") from error
            else:
                raise SelectiveCertificationError(f"unsupported input kind {spec.kind}")
        try:
            next(user)
        except StopIteration:
            return result
        raise SelectiveExecutionError("too many user input leaves")

    def _validate_staged_state(self, state) -> None:
        topology, groups = _topology(state, self._kinds)
        if _canonical_digest(topology) != self._certificate.topology_digest:
            raise SelectiveCertificationError("staged state topology changed")
        r_tokens = {
            (str(state[name].device), _storage_token(state[name]))
            for name in self._r_names
        }
        d_tokens = {
            (str(state[name].device), _storage_token(state[name]))
            for name in self._d_names
        }
        if r_tokens & d_tokens:
            raise SelectiveCertificationError("staged D aliases physical R")
        if any(groups[name] not in self._certificate.d_groups for name in self._d_names):
            raise SelectiveCertificationError("staged D group partition changed")

    def _validate_staged_physical_tokens(self, state, destination: int) -> None:
        expected = {
            name: (device, token)
            for name, device, token in self._expected_slot_tokens[destination]
        }
        actual = {
            name: (str(value.device), _storage_token(value))
            for name, value in state.items()
        }
        if actual != expected:
            raise SelectiveCertificationError(
                "staged physical storage identity changed before publication"
            )

    def _assert_r_unchanged(self, source, staged) -> None:
        representatives: dict[int, str] = {}
        for name in self._r_names:
            representatives.setdefault(self._name_to_group[name], name)
        for name in representatives.values():
            if not torch.equal(_storage_bytes(source[name]), _storage_bytes(staged[name])):
                raise SelectiveCertificationError(
                    f"raw execution changed uncertified R storage {name}"
                )

    def _run_paired_raw(self, state, inputs, target):
        read_only_tokens = {
            (str(state[name].device), _storage_token(state[name]))
            for name in self._r_names
        }
        read_only_tokens.update(
            (str(value.device), _storage_token(value))
            for value in pytree.tree_leaves((tuple(inputs), target))
            if torch.is_tensor(value)
        )
        with _ReadOnlyStorageBarrier(read_only_tokens):
            raw = self._graph_module(*self._graph_args(state, inputs))
        values = list(raw) if isinstance(raw, tuple) else [raw]
        if len(values) != len(self._signature.output_specs):
            raise SelectiveExecutionError("graph output/signature arity mismatch")
        mutations, user_outputs = {}, []
        for spec, value in zip(self._signature.output_specs, values):
            if spec.kind is OutputKind.BUFFER_MUTATION:
                mutations[spec.target] = value
            elif spec.kind is OutputKind.USER_OUTPUT:
                user_outputs.append(value)
            else:
                raise SelectiveCertificationError(f"unsupported output kind {spec.kind}")
        unknown = set(mutations) - set(self._certificate.mutation_targets)
        if unknown:
            raise SelectiveCertificationError(f"raw graph returned unknown mutations {unknown}")
        with torch.no_grad():
            for name, value in mutations.items():
                state[name].copy_(value)
        # The raw strict graph may perform compiler-hidden buffer mutation in
        # place. Authority comes exclusively from the paired decomposed
        # signature, so only its pre-certified D targets are surfaced here.
        mutations = {
            name: state[name] for name in self._certificate.mutation_targets
        }
        self._validate_staged_state(state)
        model_output = pytree.tree_unflatten(user_outputs, self._out_spec)
        loss = self._loss_from_output(model_output, target, state)
        trainable = [state[name] for name in self._certificate.trainable_targets]
        gradients = torch.autograd.grad(loss, trainable)
        updates = {
            name: self._optimizer.apply(parameter, gradient)
            for name, parameter, gradient in zip(
                self._certificate.trainable_targets, trainable, gradients
            )
        }
        return loss, mutations, updates, model_output

    def _loss_from_output(self, model_output, target, state):
        state_tokens = {
            (str(value.device), _storage_token(value)) for value in state.values()
        }
        for value in pytree.tree_leaves(model_output):
            if (
                torch.is_tensor(value)
                and (str(value.device), _storage_token(value)) in state_tokens
            ):
                raise SelectiveCertificationError(
                    "model output aliases authoritative state"
                )
        # Clone differentiably so registered loss code receives no capability
        # to graph results that could alias compiler temporaries or state.
        loss_input = pytree.tree_map_only(torch.Tensor, torch.clone, model_output)
        loss = self._loss_fn(loss_input, target)
        if not torch.is_tensor(loss) or loss.numel() != 1:
            raise SelectiveExecutionError("loss function must return one tensor scalar")
        return loss

    def _certify_against_native(
        self, module, inputs, target, cpu_rng, cuda_rng,
    ) -> None:
        """One-time registration oracle; never participates in live execution."""
        assert self._full_slots is not None
        functional_state = self._full_slots[1]
        try:
            torch.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state_all(cuda_rng)
            functional_loss, mutations, updates, functional_output = self._run_paired_raw(
                functional_state, inputs, target,
            )
            self._assert_r_unchanged(self._full_slots[0], functional_state)
            torch.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state_all(cuda_rng)
            native_output = module(*inputs)
            native_state, _ = _state_items(module)
            native_loss = self._loss_from_output(native_output, target, native_state)
            native_trainable = [
                native_state[name] for name in self._certificate.trainable_targets
            ]
            native_gradients = torch.autograd.grad(native_loss, native_trainable)
            with torch.no_grad():
                for name, parameter, gradient in zip(
                    self._certificate.trainable_targets,
                    native_trainable,
                    native_gradients,
                ):
                    parameter.copy_(self._optimizer.apply(parameter, gradient))
            expected = dict(functional_state)
            expected.update(mutations)
            expected.update(updates)
            torch.testing.assert_close(
                functional_loss.detach(), native_loss.detach(), rtol=1e-7, atol=1e-8,
            )
            functional_leaves, functional_spec = pytree.tree_flatten(functional_output)
            native_leaves, native_spec = pytree.tree_flatten(native_output)
            if functional_spec != native_spec or len(functional_leaves) != len(native_leaves):
                raise SelectiveCertificationError("raw/native output structure disagreed")
            for functional_value, native_value in zip(functional_leaves, native_leaves):
                if torch.is_tensor(functional_value) and torch.is_tensor(native_value):
                    torch.testing.assert_close(
                        functional_value, native_value, rtol=1e-7, atol=1e-8,
                    )
                elif functional_value != native_value:
                    raise SelectiveCertificationError("raw/native non-tensor output disagreed")
            topology, _ = _topology(native_state, self._kinds)
            if _canonical_digest(topology) != self._certificate.topology_digest:
                raise SelectiveCertificationError("native oracle changed state topology")
            for name in sorted(expected):
                torch.testing.assert_close(
                    expected[name], native_state[name], rtol=1e-7, atol=1e-8,
                )
            if self._runtime.device.startswith("cuda"):
                torch.cuda.current_stream(torch.device(self._runtime.device)).synchronize()
            _copy_storage_groups(
                self._full_slots[0], self._full_slots[1], self._name_to_group,
                set(self._name_to_group.values()),
            )
        except (AssertionError, RuntimeError) as error:
            raise SelectiveCertificationError(
                f"functional/native registration oracle disagreed: {error}"
            ) from error
        finally:
            torch.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state_all(cuda_rng)

    def _compact(self, committed: Mapping[str, torch.Tensor]) -> None:
        self._r_state = {name: committed[name] for name in self._r_names}
        active_d = {name: committed[name] for name in self._d_names}
        self._d_slots = [None, None]  # type: ignore[list-item]
        self._d_slots[self._active] = active_d
        self._d_slots[1 - self._active] = _clone_persistent(active_d)
        self._full_slots = None

    def _restore_inactive(self, source: int, destination: int) -> None:
        """Rebuild private staging after any pre-publication failure."""
        if self._full_slots is not None:
            self._full_slots[destination] = _clone_persistent(
                self._full_slots[source]
            )
        else:
            assert self._d_slots is not None
            self._d_slots[destination] = _clone_persistent(self._d_slots[source])
        self._expected_slot_tokens = self._slot_tokens()

    def detach_authoritative_images(self) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Transfer R/D images out of the capsule after registration.

        The capsule retains capture, lineage, unbound raw execution, barrier,
        and oracle. Production Text/Data must not remain capsule-owned.
        """
        if not self._owns_authoritative_slots():
            raise SelectiveExecutionError("capsule has already released authoritative storage")
        committed = self._state_for_slot(self._active)
        r_state = {name: committed[name] for name in self._r_names}
        d_state = {name: committed[name] for name in self._d_names}
        self._full_slots = None
        self._r_state = None
        self._d_slots = None
        self._expected_slot_tokens = None
        return r_state, d_state

    def execute_on_staged(
        self,
        state: Mapping[str, torch.Tensor],
        inputs: Sequence[torch.Tensor],
        target: torch.Tensor,
        *,
        destination_tokens: Mapping[str, tuple[str, int]],
    ) -> tuple[Any, dict[str, torch.Tensor], dict[str, torch.Tensor], Any]:
        """Run the unbound raw graph on caller-owned staged tensors.

        Does not publish capsule slots, receipts, or versions. The caller owns
        CAS publication and the CUDA publication sync.
        """
        self.admit_on_staged(inputs, target)
        loss, mutations, updates, model_output = self.compute_on_staged(
            state, inputs, target,
        )
        self.check_on_staged(state, destination_tokens)
        return loss, mutations, updates, model_output

    def admit_on_staged(
        self, inputs: Sequence[torch.Tensor], target: torch.Tensor,
    ) -> None:
        _require_plain_tensors(inputs, target)
        guard = _tree_guard((tuple(inputs), target))
        if _rpc_input_guard(guard) != _rpc_input_guard(self._guard):
            raise CapsuleGuardMismatch("uncertified guard refuses before compact execution")
        self._admit_lineage()

    def compute_on_staged(
        self,
        state: Mapping[str, torch.Tensor],
        inputs: Sequence[torch.Tensor],
        target: torch.Tensor,
    ) -> tuple[Any, dict[str, torch.Tensor], dict[str, torch.Tensor], Any]:
        loss, mutations, updates, model_output = self._run_paired_raw(
            state, inputs, target,
        )
        candidate = {**mutations, **updates}
        if set(candidate) != (
            set(self._certificate.mutation_targets)
            | set(self._certificate.trainable_targets)
        ):
            raise SelectiveCertificationError("explicit D output set changed")
        with torch.no_grad():
            for name, value in candidate.items():
                state[name].copy_(value)
        return loss, mutations, updates, model_output

    def ensure_trainable_grads(
        self, state: Mapping[str, torch.Tensor],
    ) -> None:
        """Preallocate static ``.grad`` storages for capturable backward."""
        for name in self._certificate.trainable_targets:
            parameter = state[name]
            if parameter.grad is None:
                parameter.grad = torch.zeros_like(parameter)

    def compute_capturable_on_staged(
        self,
        state: Mapping[str, torch.Tensor],
        inputs: Sequence[torch.Tensor],
        target: torch.Tensor,
        *,
        static_loss: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, torch.Tensor], Any]:
        """Barrier-preserving capturable step: backward into ``.grad``, in-place SGD.

        Keeps ``_ReadOnlyStorageBarrier`` around the unbound raw forward. Writes
        BN mutations with ``copy_``, runs ``loss.backward()`` into preallocated
        trainable ``.grad`` storages, then applies SGD with in-place ``add_``.
        The scalar loss is copied into ``static_loss`` so its storage remains
        live after a CUDA-graph capture context. Does not call
        ``torch.autograd.grad`` or ``FunctionalSGD.apply``.
        """
        if (
            not torch.is_tensor(static_loss)
            or static_loss.shape != ()
            or static_loss.device != next(
                iter(state.values())
            ).device
        ):
            raise SelectiveExecutionError(
                "static_loss must be a 0-d tensor on the staged device"
            )
        read_only_tokens = {
            (str(state[name].device), _storage_token(state[name]))
            for name in self._r_names
        }
        read_only_tokens.update(
            (str(value.device), _storage_token(value))
            for value in pytree.tree_leaves((tuple(inputs), target))
            if torch.is_tensor(value)
        )
        with _ReadOnlyStorageBarrier(read_only_tokens):
            raw = self._graph_module(*self._graph_args(state, inputs))
        values = list(raw) if isinstance(raw, tuple) else [raw]
        if len(values) != len(self._signature.output_specs):
            raise SelectiveExecutionError("graph output/signature arity mismatch")
        mutations, user_outputs = {}, []
        for spec, value in zip(self._signature.output_specs, values):
            if spec.kind is OutputKind.BUFFER_MUTATION:
                mutations[spec.target] = value
            elif spec.kind is OutputKind.USER_OUTPUT:
                user_outputs.append(value)
            else:
                raise SelectiveCertificationError(f"unsupported output kind {spec.kind}")
        unknown = set(mutations) - set(self._certificate.mutation_targets)
        if unknown:
            raise SelectiveCertificationError(f"raw graph returned unknown mutations {unknown}")
        with torch.no_grad():
            for name, value in mutations.items():
                state[name].copy_(value)
        mutations = {
            name: state[name] for name in self._certificate.mutation_targets
        }
        self._validate_staged_state(state)
        model_output = pytree.tree_unflatten(user_outputs, self._out_spec)
        if self.inference_only:
            with torch.no_grad():
                static_loss.zero_()
            return static_loss, mutations, {}, model_output
        loss = self._loss_from_output(model_output, target, state)
        trainable_names = self._certificate.trainable_targets
        for name in trainable_names:
            parameter = state[name]
            if parameter.grad is None:
                raise SelectiveExecutionError(
                    "trainable .grad must be preallocated before capturable compute"
                )
            parameter.grad.zero_()
        loss.backward()
        learning_rate = float(self._optimizer.learning_rate)
        with torch.no_grad():
            for name in trainable_names:
                state[name].add_(state[name].grad, alpha=-learning_rate)
        updates = {name: state[name] for name in trainable_names}
        candidate = {**mutations, **updates}
        if set(candidate) != (
            set(self._certificate.mutation_targets)
            | set(self._certificate.trainable_targets)
        ):
            raise SelectiveCertificationError("explicit D output set changed")
        with torch.no_grad():
            static_loss.copy_(loss.detach())
        return static_loss, mutations, updates, model_output

    def check_on_staged(
        self,
        state: Mapping[str, torch.Tensor],
        destination_tokens: Mapping[str, tuple[str, int]],
    ) -> None:
        actual = {
            name: (str(value.device), _storage_token(value))
            for name, value in state.items()
        }
        if dict(actual) != dict(destination_tokens):
            raise SelectiveCertificationError(
                "staged physical storage identity changed before publication"
            )
        r_tokens = {actual[name] for name in self._r_names}
        d_tokens = {actual[name] for name in self._d_names}
        if r_tokens & d_tokens:
            raise SelectiveCertificationError("staged D aliases physical R")

    def state_snapshot(self) -> Mapping[str, torch.Tensor]:
        return _clone_persistent(self._state_for_slot(self._active))

    def physical_accounting(self) -> dict[str, int]:
        d = sum(self._group_bytes[group] for group in self._certificate.d_groups)
        r = sum(self._group_bytes[group] for group in self._certificate.r_groups)
        state = self._state_for_slot(self._active)
        if self._full_slots is None:
            assert self._d_slots is not None and self._r_state is not None
            physical = len({
                (str(tensor.device), _storage_token(tensor)): int(tensor.untyped_storage().nbytes())
                for mapping in (self._r_state, *self._d_slots)
                for tensor in mapping.values()
            })
            physical_bytes = sum({
                (str(tensor.device), _storage_token(tensor)): int(tensor.untyped_storage().nbytes())
                for mapping in (self._r_state, *self._d_slots)
                for tensor in mapping.values()
            }.values())
        else:
            physical = len({_storage_token(t) for slot in self._full_slots for t in slot.values()})
            physical_bytes = sum({
                _storage_token(t): int(t.untyped_storage().nbytes())
                for slot in self._full_slots for t in slot.values()
            }.values())
        return {
            "R_bytes": r, "D_bytes": d,
            "expected_compact_bytes": r + 2 * d,
            "physical_state_bytes": physical_bytes,
            "physical_storage_count": physical,
        }

    def execute(
        self, *inputs: torch.Tensor, target: torch.Tensor,
        request_id: str | None = None,
    ) -> tuple[Any, SelectiveReceipt]:
        if request_id is None:
            request_id = f"selective-{uuid.uuid4().hex}"
        elif type(request_id) is not str or not request_id:
            raise ValueError("request_id must be a nonempty exact str")
        if not self._owns_authoritative_slots():
            raise SelectiveExecutionError(
                "capsule no longer owns authoritative storage; execute against staged tensors"
            )
        _require_plain_tensors(inputs, target)
        guard = _tree_guard((tuple(inputs), target))
        if guard != self._guard:
            raise CapsuleGuardMismatch("uncertified guard refuses before compact execution")
        with self._lock:
            self._validate_certificate()
            prior = self._receipts.get(request_id)
            versions_before = (
                dict(prior[1].versions_before) if prior is not None
                else dict(self._versions)
            )
            request_digest = _canonical_digest({
                "request_id": request_id,
                "certificate": self._certificate.identity_digest,
                "versions": versions_before,
                "inputs": _tree_content_digest((tuple(inputs), target)),
            })
            if prior is not None:
                digest, receipt, output = prior
                if digest != request_digest:
                    raise SelectiveExecutionError("request identity conflict")
                return _clone_output_tree(output), _public_receipt(receipt, replayed=True)

            source, destination = self._active, 1 - self._active
            mode = (
                "COPY_ALL_PAIRED_CERTIFICATION" if not self._certified_published
                else "SELECTIVE_PAIRED_RAW"
            )
            if self._full_slots is not None:
                _copy_storage_groups(
                    self._full_slots[source], self._full_slots[destination],
                    self._name_to_group, set(self._name_to_group.values()),
                )
                staged = self._full_slots[destination]
            else:
                assert self._d_slots is not None and self._r_state is not None
                _copy_storage_groups(
                    self._d_slots[source], self._d_slots[destination],
                    {name: self._name_to_group[name] for name in self._d_names},
                    set(self._certificate.d_groups),
                )
                staged = {**self._r_state, **self._d_slots[destination]}
            cpu_rng = torch.get_rng_state().clone()
            cuda_rng = None
            if self._runtime.device.startswith("cuda"):
                cuda_rng = torch.cuda.get_rng_state(torch.device(self._runtime.device)).clone()
            r_snapshot = _snapshot_r_bytes(
                staged, self._r_names, self._name_to_group,
            )
            try:
                loss, mutations, updates, _model_output = self._run_paired_raw(
                    staged, inputs, target,
                )
                self._validate_staged_state(staged)
                self._validate_staged_physical_tokens(staged, destination)
                if self._full_slots is not None:
                    self._assert_r_unchanged(self._full_slots[source], staged)
                elif not _r_bytes_match(
                    staged, r_snapshot, self._r_names, self._name_to_group,
                ):
                    _restore_r_bytes(
                        staged, r_snapshot, self._r_names, self._name_to_group,
                    )
                    raise SelectiveCertificationError(
                        "raw execution changed uncertified R storage"
                    )
                candidate = {**mutations, **updates}
                if set(candidate) != (
                    set(self._certificate.mutation_targets)
                    | set(self._certificate.trainable_targets)
                ):
                    raise SelectiveCertificationError("explicit D output set changed")
                with torch.no_grad():
                    for name, value in candidate.items():
                        staged[name].copy_(value)
                published = _clone_output_tree(loss.detach())
                replay_output = _clone_output_tree(published)
                if self._runtime.device.startswith("cuda"):
                    torch.cuda.current_stream(
                        torch.device(self._runtime.device)
                    ).synchronize()
            except BaseException:
                torch.set_rng_state(cpu_rng)
                if cuda_rng is not None:
                    torch.cuda.set_rng_state(cuda_rng, torch.device(self._runtime.device))
                self._restore_inactive(source, destination)
                _restore_r_bytes(
                    staged, r_snapshot, self._r_names, self._name_to_group,
                )
                raise
            output_bytes = sum({
                _storage_token(value): int(value.untyped_storage().nbytes())
                for value in pytree.tree_leaves(replay_output) if torch.is_tensor(value)
            }.values())
            if (
                len(self._receipts) + 1 > self.max_replay_entries
                or self._replay_bytes + output_bytes > self.max_replay_output_bytes
            ):
                torch.set_rng_state(cpu_rng)
                if cuda_rng is not None:
                    torch.cuda.set_rng_state(cuda_rng, torch.device(self._runtime.device))
                self._restore_inactive(source, destination)
                raise SelectiveExecutionError("replay quota exceeded before publication")
            for name in self._d_names:
                self._versions[name] += 1
            self._active = destination
            if not self._certified_published:
                self._certified_published = True
                assert self._full_slots is not None
                self._compact(self._full_slots[self._active])
                self._expected_slot_tokens = self._slot_tokens()
            accounting = self.physical_accounting()
            receipt = SelectiveReceipt(
                request_id=request_id, request_digest=request_digest,
                certificate_digest=self._certificate.identity_digest,
                mode=mode, versions_before=versions_before,
                versions_after=dict(self._versions), d_bytes=accounting["D_bytes"],
                r_bytes=accounting["R_bytes"],
                physical_state_bytes=accounting["physical_state_bytes"],
            )
            self._receipts[request_id] = (request_digest, receipt, replay_output)
            self._replay_bytes += output_bytes
            return published, _public_receipt(receipt)


__all__ = [
    "CompilerSelectiveCapsule", "FunctionalCrossEntropy", "FunctionalSGD",
    "SelectiveCertificate",
    "SelectiveCertificationError", "SelectiveExecutionError", "SelectiveReceipt",
]
