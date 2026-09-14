"""Typed adapter from the existing paired-export capsule to Contract V2.

This module owns no process, session, receipt, version, or publication table.
It is an admitted executor only; ``ProcessAuthority`` and its state backend own
all lifecycle and state authority.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from typing import Any, Callable, Mapping, MutableMapping, Sequence

import torch

from djinn.core.continuation_bundle import (
    ContinuationBundle, build_continuation, rebind_continuation_identity,
)
from djinn.server.compiler_selective_capsule import (
    CompilerSelectiveCapsule,
    SelectiveCertificationError,
    _r_bytes_match,
    _restore_r_bytes,
    _snapshot_r_bytes,
    _storage_bytes,
    _storage_token,
)
from djinn.server.guarded_semantic_capsule import _canonical_digest


DEFENSIVE_TEXT_SNAPSHOT = "defensive-snapshot-v1"
CERTIFIED_TEXT_PREWRITE = "certified-prewrite-v2"
_TEXT_ENFORCEMENT_MODES = frozenset({
    DEFENSIVE_TEXT_SNAPSHOT,
    CERTIFIED_TEXT_PREWRITE,
})
EAGER_EXECUTION = "exported-eager-v1"
CUDA_GRAPH_EXECUTION = "cuda-graph-ping-pong-v1"
_EXECUTION_ENGINES = frozenset({EAGER_EXECUTION, CUDA_GRAPH_EXECUTION})
_CACHE_MISSING = object()


@dataclass
class _CapturedReplay:
    graph: Any
    inputs: tuple[torch.Tensor, ...]
    target: torch.Tensor
    loss: torch.Tensor
    gradients: tuple[torch.Tensor, ...]
    source_tokens: tuple[tuple[str, int], ...]
    pool_id: tuple[int, int]
    non_allocator_bytes: int


def _unique_storage_bytes(tensors: Sequence[torch.Tensor]) -> int:
    """Count replay-owned storage once, including aliases and views."""
    storages: dict[tuple[str, int], int] = {}
    for tensor in tensors:
        if not isinstance(tensor, torch.Tensor):
            continue
        key = (str(tensor.device), _storage_token(tensor))
        storages.setdefault(key, int(tensor.untyped_storage().nbytes()))
    return sum(storages.values())


def _graph_pool_reserved_bytes(pool_ids: set[tuple[int, int]]) -> int:
    """Return physical allocator segments retained by named graph pools.

    ``allocated_bytes`` is not a capacity measure: a graph-private pool keeps
    complete allocator segments unavailable to other pools.  Snapshot failure
    is fail-closed at the caller, which retains the registered envelope.
    """
    total = 0
    for segment in torch.cuda.memory_snapshot():
        raw_pool = segment.get("segment_pool_id", (0, 0))
        pool_id = tuple(int(value) for value in raw_pool)
        if pool_id in pool_ids:
            total += int(segment["total_size"])
    return total


def captured_selective_marker(*, tensors, metadata, inputs):
    """Registry identity marker; a backend must never execute this function."""
    raise RuntimeError("captured selective marker is not an executable program")


def _named_state_digest(tensors: Mapping[str, torch.Tensor]) -> str:
    groups: dict[tuple[str, int], int] = {}
    storage_records: dict[int, Mapping[str, Any]] = {}
    views = []
    for name in sorted(tensors):
        tensor = tensors[name]
        key = (str(tensor.device), _storage_token(tensor))
        group = groups.setdefault(key, len(groups))
        if group not in storage_records:
            payload = _storage_bytes(tensor).detach().to("cpu").contiguous()
            storage_records[group] = {
                "group": group,
                "nbytes": int(tensor.untyped_storage().nbytes()),
                "sha256": hashlib.sha256(payload.numpy().tobytes()).hexdigest(),
            }
        views.append({
            "name": name, "group": group, "dtype": str(tensor.dtype),
            "shape": list(tensor.shape), "stride": list(tensor.stride()),
            "storage_offset": int(tensor.storage_offset()),
            "requires_grad": bool(tensor.requires_grad),
        })
    return _canonical_digest({
        "schema": "djinn.named-selective-seed/v1",
        "storages": [storage_records[index] for index in sorted(storage_records)],
        "views": views,
    })


def named_manifest_digest(
    *,
    storages: Sequence[Mapping[str, Any]],
    tensors: Sequence[Mapping[str, Any]],
    names: Sequence[str],
) -> str:
    """Derive the tensor digest from a validated continuation manifest.

    Complete per-storage SHA-256 values bind the bytes transitively.  Physical
    pointers, session IDs, continuation IDs, and bundle-local storage labels do
    not enter the identity, so independently materialized equal artifacts can
    share while equal-valued but differently aliased artifacts cannot.
    """
    storage_by_id = {str(entry["storage_id"]): entry for entry in storages}
    tensor_by_name = {str(entry["name"]): entry for entry in tensors}
    selected = tuple(sorted(str(name) for name in names))
    if len(set(selected)) != len(selected) or not set(selected) <= set(tensor_by_name):
        raise SelectiveCertificationError("shared Text manifest has invalid names")
    groups: dict[str, int] = {}
    storage_records: dict[int, Mapping[str, Any]] = {}
    views = []
    for name in selected:
        tensor = tensor_by_name[name]
        storage_id = str(tensor["storage_id"])
        storage = storage_by_id.get(storage_id)
        if storage is None:
            raise SelectiveCertificationError("shared Text manifest references unknown storage")
        group = groups.setdefault(storage_id, len(groups))
        if group not in storage_records:
            storage_records[group] = {
                "group": group,
                "nbytes": int(storage["nbytes"]),
                "sha256": str(storage["sha256"]),
            }
        views.append({
            "name": name,
            "group": group,
            "dtype": str(tensor["dtype"]),
            "shape": [int(value) for value in tensor["shape"]],
            "stride": [int(value) for value in tensor["stride"]],
            "storage_offset": int(tensor["storage_offset"]),
            "requires_grad": bool(tensor.get("requires_grad", False)),
        })
    return _canonical_digest({
        "schema": "djinn.named-selective-seed/v1",
        "storages": [storage_records[index] for index in sorted(storage_records)],
        "views": views,
    })


class CapturedSelectiveProgram:
    """One sealed paired-export executor with explicit R/D and byte bounds."""

    execution_kind = "certified-selective-capsule-v1"
    input_schema = {
        "model_inputs": {"kind": "list", "of": "tensor"},
        "target": "tensor",
    }
    output_schema = {"loss": "tensor"}

    def __init__(
        self,
        capsule: CompilerSelectiveCapsule,
        *,
        workspace_bound_bytes: int,
        retained_graph_bound_bytes: int | None = None,
        graph_exec_overhead_bound_bytes: int | None = None,
        retained_graph_safety_margin_bytes: int | None = None,
        output_bound_bytes: int,
        text_enforcement: str = DEFENSIVE_TEXT_SNAPSHOT,
        execution_engine: str = EAGER_EXECUTION,
    ) -> None:
        if not isinstance(capsule, CompilerSelectiveCapsule):
            raise TypeError("capsule must be CompilerSelectiveCapsule")
        if type(workspace_bound_bytes) is not int or workspace_bound_bytes < 0:
            raise ValueError("workspace_bound_bytes must be a non-negative exact integer")
        if retained_graph_bound_bytes is None:
            retained_graph_bound_bytes = (
                workspace_bound_bytes
                if execution_engine == CUDA_GRAPH_EXECUTION else 0
            )
        if type(retained_graph_bound_bytes) is not int or retained_graph_bound_bytes < 0:
            raise ValueError(
                "retained_graph_bound_bytes must be a non-negative exact integer"
            )
        if execution_engine == CUDA_GRAPH_EXECUTION and retained_graph_bound_bytes <= 0:
            raise ValueError("CUDA Graph execution requires a positive retained bound")
        if (
            graph_exec_overhead_bound_bytes is not None
            and (
                type(graph_exec_overhead_bound_bytes) is not int
                or graph_exec_overhead_bound_bytes < 0
            )
        ):
            raise ValueError(
                "graph_exec_overhead_bound_bytes must be a non-negative exact integer"
            )
        if (
            retained_graph_safety_margin_bytes is not None
            and graph_exec_overhead_bound_bytes is None
        ):
            raise ValueError(
                "measured settlement requires a graph executable overhead bound"
            )
        if execution_engine != CUDA_GRAPH_EXECUTION and (
            retained_graph_bound_bytes
            or graph_exec_overhead_bound_bytes is not None
            or retained_graph_safety_margin_bytes is not None
        ):
            raise ValueError(
                "retained CUDA Graph resources require CUDA Graph execution"
            )
        if (
            retained_graph_safety_margin_bytes is not None
            and (
                type(retained_graph_safety_margin_bytes) is not int
                or retained_graph_safety_margin_bytes < 0
                or retained_graph_safety_margin_bytes > retained_graph_bound_bytes
            )
        ):
            raise ValueError(
                "retained graph safety margin must fit the retained bound"
            )
        if type(output_bound_bytes) is not int or output_bound_bytes <= 0:
            raise ValueError("output_bound_bytes must be a positive exact integer")
        if text_enforcement not in _TEXT_ENFORCEMENT_MODES:
            raise ValueError(f"unsupported Text enforcement mode {text_enforcement!r}")
        if execution_engine not in _EXECUTION_ENGINES:
            raise ValueError(f"unsupported execution engine {execution_engine!r}")
        if execution_engine == CUDA_GRAPH_EXECUTION and text_enforcement != CERTIFIED_TEXT_PREWRITE:
            raise ValueError("CUDA Graph execution requires certified pre-write Text")
        capsule.revalidate_and_pin_lineage()
        self._capsule = capsule
        self.workspace_bound_bytes = workspace_bound_bytes
        self.retained_graph_bound_bytes = retained_graph_bound_bytes
        self.graph_exec_overhead_bound_bytes = graph_exec_overhead_bound_bytes
        self.retained_graph_safety_margin_bytes = retained_graph_safety_margin_bytes
        self.output_bound_bytes = output_bound_bytes
        self._text_enforcement = text_enforcement
        self._execution_engine = execution_engine
        graph_pool_policy = (
            "serialized-shared-pool-v1"
            if execution_engine == CUDA_GRAPH_EXECUTION else "not-applicable"
        )
        self.deployment_digest = capsule.certificate.identity_digest
        self.execution_policy_digest = _canonical_digest({
            "schema": "djinn.captured-execution-policy/v2",
            "capsule_certificate": self.deployment_digest,
            "text_enforcement": text_enforcement,
            "execution_engine": execution_engine,
            "workspace_bound_bytes": workspace_bound_bytes,
            "retained_graph_bound_bytes": retained_graph_bound_bytes,
            "graph_exec_overhead_bound_bytes": graph_exec_overhead_bound_bytes,
            "retained_graph_safety_margin_bytes": retained_graph_safety_margin_bytes,
            "graph_pool_policy": graph_pool_policy,
            "output_bound_bytes": output_bound_bytes,
        })
        self.writable_names = tuple(sorted(capsule._d_names))
        self.read_only_names = tuple(sorted(capsule._r_names))
        self.compiler_receipt = {
            "schema": self.execution_kind,
            "certificate": asdict(capsule.certificate),
            "writable_names": list(self.writable_names),
            "read_only_names": list(self.read_only_names),
            "workspace_bound_bytes": workspace_bound_bytes,
            "retained_graph_bound_bytes": retained_graph_bound_bytes,
            "graph_exec_overhead_bound_bytes": graph_exec_overhead_bound_bytes,
            "retained_graph_safety_margin_bytes": retained_graph_safety_margin_bytes,
            "graph_pool_policy": graph_pool_policy,
            "output_bound_bytes": output_bound_bytes,
            "text_enforcement": text_enforcement,
            "execution_engine": execution_engine,
            "execution_policy_digest": self.execution_policy_digest,
            "text_enforcement_boundary": (
                "strict-exported-ATen-graph+schema-prewrite-barrier+"
                "registered-loss+registered-optimizer"
                if text_enforcement == CERTIFIED_TEXT_PREWRITE
                else "complete-read-only-storage-byte-snapshot+restore"
            ),
            "resource_bound_source": (
                "measured-pool-settlement-with-registered-margin-v1"
                if graph_exec_overhead_bound_bytes is not None
                else "explicit-conservative-shared-pool-envelope-v1"
            ),
        }
        self._seed: dict[str, torch.Tensor] | None = None
        self._seed_bundle: ContinuationBundle | None = None
        self._seed_released = False
        self.seed_state_digest: str | None = None
        self.text_state_digest: str | None = None

    @property
    def text_enforcement(self) -> str:
        return self._text_enforcement

    @property
    def execution_engine(self) -> str:
        return self._execution_engine

    def detach_seed(self, *, session_id: str, continuation_id: str) -> ContinuationBundle:
        """Move the capsule's one authoritative image into a continuation seed."""
        if self._seed_released:
            raise SelectiveExecutionError(
                "registration seed was sealed; no further sessions may be created"
            )
        if self._seed is None:
            r_state, d_state = self._capsule.detach_authoritative_images()
            self._seed = {**r_state, **d_state}
            self.seed_state_digest = _named_state_digest(self._seed)
            self.text_state_digest = _named_state_digest({
                name: self._seed[name] for name in self.read_only_names
            })
            self.compiler_receipt["seed_state_digest"] = self.seed_state_digest
            self.compiler_receipt["text_state_digest"] = self.text_state_digest
        bundle = build_continuation(
            session_id=session_id,
            continuation_id=continuation_id,
            tensors=self._seed,
            metadata={
                "captured_certificate": self.deployment_digest,
                "shared_text": {
                    "schema": "djinn.shared-text-seed/v1",
                    "digest": self.text_state_digest,
                    "names": list(self.read_only_names),
                },
            },
        )
        if self._seed_bundle is None:
            self._seed_bundle = bundle
        return bundle

    def rebind_seed(self, *, session_id: str, continuation_id: str) -> ContinuationBundle:
        """Rebind a frozen seed identity without restaging its payload."""
        if self._seed_released:
            raise SelectiveExecutionError(
                "registration seed was sealed; no further sessions may be created"
            )
        # Establish the authoritative seed once, then reuse its bytes for all
        # subsequent trial identities.  The helper still validates the bundle
        # before producing a new digest-bearing envelope.
        if self._seed_bundle is None:
            self.detach_seed(session_id="template-seed", continuation_id="template-root")
        assert self._seed_bundle is not None
        return rebind_continuation_identity(
            self._seed_bundle, session_id=session_id, continuation_id=continuation_id,
        )

    def release_registration_seed(self) -> int:
        """Destroy the post-registration GPU template after a fleet is admitted.

        Contract V2's backend owns every live root and its shared Text catalog.
        Keeping this convenience template would be an unaccounted second model
        copy.  Sealing is irreversible and deliberately prevents later session
        creation from silently recreating that copy.
        """

        if self._seed_released:
            return 0
        if self._seed is None:
            raise SelectiveExecutionError("registration seed has not been detached")
        representatives: dict[tuple[str, int], int] = {}
        for tensor in self._seed.values():
            key = (str(tensor.device), int(tensor.untyped_storage().data_ptr()))
            representatives[key] = int(tensor.untyped_storage().nbytes())
        released = sum(representatives.values())
        self._seed.clear()
        self._seed = None
        self._seed_released = True
        return released

    def validate(self, *, full: bool = False) -> None:
        if full:
            self._capsule.revalidate_and_pin_lineage()
        else:
            self._capsule._admit_lineage()
        if self.deployment_digest != self._capsule.certificate.identity_digest:
            raise SelectiveCertificationError("captured deployment identity changed")
        if set(self.writable_names) != set(self._capsule._d_names):
            raise SelectiveCertificationError("captured writable set changed")
        if set(self.read_only_names) != set(self._capsule._r_names):
            raise SelectiveCertificationError("captured read-only set changed")
        if self.compiler_receipt.get("text_enforcement") != self.text_enforcement:
            raise SelectiveCertificationError("captured Text enforcement changed")
        if self.compiler_receipt.get("execution_engine") != self.execution_engine:
            raise SelectiveCertificationError("captured execution engine changed")
        expected_policy = _canonical_digest({
            "schema": "djinn.captured-execution-policy/v2",
            "capsule_certificate": self.deployment_digest,
            "text_enforcement": self.text_enforcement,
            "execution_engine": self.execution_engine,
            "workspace_bound_bytes": self.workspace_bound_bytes,
            "retained_graph_bound_bytes": self.retained_graph_bound_bytes,
            "graph_exec_overhead_bound_bytes": self.graph_exec_overhead_bound_bytes,
            "retained_graph_safety_margin_bytes": self.retained_graph_safety_margin_bytes,
            "graph_pool_policy": (
                "serialized-shared-pool-v1"
                if self.execution_engine == CUDA_GRAPH_EXECUTION
                else "not-applicable"
            ),
            "output_bound_bytes": self.output_bound_bytes,
        })
        if (
            expected_policy != self.execution_policy_digest
            or self.compiler_receipt.get("execution_policy_digest") != expected_policy
        ):
            raise SelectiveCertificationError("captured execution policy changed")

    def retained_graph_accounting(
        self,
        cache: Mapping[frozenset[tuple[str, int]], _CapturedReplay | None],
        *,
        complete: bool,
    ) -> Mapping[str, Any]:
        """Settle a complete two-slot cache or retain its registered envelope.

        The first accepted graph charges the complete shared-pool envelope.
        This makes later growth of the already-authoritative pool safe even if
        capture of the second graph fails.  Only a complete cache can settle
        down to measured retained capacity.
        """
        accepted = tuple(
            replay for replay in cache.values()
            if isinstance(replay, _CapturedReplay)
        )
        if not accepted:
            return {
                "charge_bytes": 0,
                "measured_bytes": 0,
                "pool_reserved_bytes": 0,
                "external_storage_bytes": 0,
                "non_allocator_bytes": 0,
                "method": "no-accepted-graph-v1",
                "pool_ids": (),
            }
        pool_ids = {replay.pool_id for replay in accepted}
        if len(pool_ids) != 1:
            raise SelectiveCertificationError(
                "serialized ping-pong graphs do not share one allocator pool"
            )
        if self.graph_exec_overhead_bound_bytes is None:
            return {
                "charge_bytes": self.retained_graph_bound_bytes,
                "measured_bytes": None,
                "pool_reserved_bytes": None,
                "external_storage_bytes": None,
                "non_allocator_bytes": None,
                "method": "registered-shared-pool-envelope-v1",
                "pool_ids": tuple(sorted(pool_ids)),
            }
        try:
            pool_reserved = _graph_pool_reserved_bytes(pool_ids)
        except (RuntimeError, KeyError, TypeError, ValueError):
            return {
                "charge_bytes": self.retained_graph_bound_bytes,
                "measured_bytes": None,
                "pool_reserved_bytes": None,
                "external_storage_bytes": None,
                "non_allocator_bytes": None,
                "method": "snapshot-unavailable-envelope-v1",
                "pool_ids": tuple(sorted(pool_ids)),
            }
        resources: list[torch.Tensor] = []
        for replay in accepted:
            resources.extend(replay.inputs)
            resources.extend((replay.target, replay.loss))
            resources.extend(replay.gradients)
        external = _unique_storage_bytes(resources)
        observed_non_allocator = sum(
            replay.non_allocator_bytes for replay in accepted
        )
        certified_exec_overhead = (
            len(accepted) * self.graph_exec_overhead_bound_bytes
        )
        non_allocator = max(observed_non_allocator, certified_exec_overhead)
        measured = pool_reserved + external + non_allocator
        measured_with_margin = measured + (
            self.retained_graph_safety_margin_bytes or 0
        )
        if measured_with_margin > self.retained_graph_bound_bytes:
            raise SelectiveCertificationError(
                "measured retained CUDA Graph resources exceed their registered bound"
            )
        if not complete:
            return {
                "charge_bytes": self.retained_graph_bound_bytes,
                "measured_bytes": measured,
                "pool_reserved_bytes": pool_reserved,
                "external_storage_bytes": external,
                "non_allocator_bytes": non_allocator,
                "observed_non_allocator_bytes": observed_non_allocator,
                "certified_graph_exec_overhead_bytes": certified_exec_overhead,
                "method": "measured-partial-cache+registered-envelope-v1",
                "pool_ids": tuple(sorted(pool_ids)),
            }
        return {
            "charge_bytes": measured_with_margin,
            "measured_bytes": measured,
            "pool_reserved_bytes": pool_reserved,
            "external_storage_bytes": external,
            "non_allocator_bytes": non_allocator,
            "observed_non_allocator_bytes": observed_non_allocator,
            "certified_graph_exec_overhead_bytes": certified_exec_overhead,
            "method": "allocator-pool+owned-storage+driver-delta+margin-v1",
            "pool_ids": tuple(sorted(pool_ids)),
        }

    def validate_seed(self, tensors: Mapping[str, torch.Tensor]) -> None:
        """Bind a fresh Contract V2 root to the capsule's certified seed."""
        self.validate()
        expected = set(self.writable_names) | set(self.read_only_names)
        if set(tensors) != expected:
            raise SelectiveCertificationError("captured seed state-name set changed")
        if self.seed_state_digest is None or _named_state_digest(tensors) != self.seed_state_digest:
            raise SelectiveCertificationError("captured seed bundle does not match certificate")
        self._capsule._validate_staged_state(tensors)

    def __call__(self, *, tensors, metadata, inputs) -> dict[str, Any]:
        self.validate()
        model_inputs = tuple(inputs["model_inputs"])
        target = inputs["target"]
        destination_tokens = {
            name: (str(tensor.device), _storage_token(tensor))
            for name, tensor in tensors.items()
        }
        # In certified mode the capsule's ATen-only graph plus pre-op physical
        # storage barrier is the load-bearing Text invariant.  The explicit
        # reference mode retains a complete rollback image for comparison.
        defensive = self.text_enforcement == DEFENSIVE_TEXT_SNAPSHOT
        r_snapshot = (
            _snapshot_r_bytes(
                tensors, self._capsule._r_names, self._capsule._name_to_group,
            )
            if defensive else None
        )
        try:
            loss, _mutations, _updates, _model_output = self._capsule.execute_on_staged(
                tensors, model_inputs, target, destination_tokens=destination_tokens,
            )
            device = next(iter(tensors.values())).device
            if device.type == "cuda":
                torch.cuda.current_stream(device).synchronize()
            if defensive and not _r_bytes_match(
                tensors, r_snapshot,
                self._capsule._r_names, self._capsule._name_to_group,
            ):
                raise SelectiveCertificationError(
                    "captured execution changed read-only Text bytes"
                )
        except BaseException:
            if defensive:
                _restore_r_bytes(
                    tensors, r_snapshot,
                    self._capsule._r_names, self._capsule._name_to_group,
                )
            raise
        return {
            "tensors": tensors,
            "metadata": metadata,
            "outputs": {"loss": loss.detach()},
            "executor": EAGER_EXECUTION,
        }

    def execute_with_cuda_graph(
        self,
        *,
        tensors: Mapping[str, torch.Tensor],
        metadata: Any,
        inputs: Mapping[str, Any],
        cache: MutableMapping[frozenset[tuple[str, int]], _CapturedReplay | None],
        restore_staged: Callable[[], None],
        state_copy_pairs: Sequence[tuple[torch.Tensor, torch.Tensor]],
    ) -> dict[str, Any]:
        """Capture/replay one exact D-address slot, restoring before publication."""
        if self.execution_engine != CUDA_GRAPH_EXECUTION:
            raise SelectiveCertificationError("program is not registered for CUDA Graph execution")
        self.validate()
        model_inputs = tuple(inputs["model_inputs"])
        target = inputs["target"]
        if not tensors or next(iter(tensors.values())).device.type != "cuda":
            return self(tensors=tensors, metadata=metadata, inputs=inputs)
        destination_tokens = {
            name: (str(tensor.device), _storage_token(tensor))
            for name, tensor in tensors.items()
        }
        self._capsule.admit_on_staged(model_inputs, target)
        slot_key = frozenset(
            destination_tokens[name] for name in self.writable_names
        )
        source_tokens = tuple(
            (str(source.device), _storage_token(source))
            for _destination, source in state_copy_pairs
        )

        def copy_committed_state() -> None:
            with torch.no_grad():
                for destination, source in state_copy_pairs:
                    destination.copy_(source, non_blocking=True)

        captured = cache.get(slot_key, _CACHE_MISSING)
        if captured is not _CACHE_MISSING and captured is not None:
            assert isinstance(captured, _CapturedReplay)
            if captured.source_tokens != source_tokens:
                raise SelectiveCertificationError(
                    "captured source generation physical identity changed"
                )
            for static, incoming in zip(captured.inputs, model_inputs):
                if static.data_ptr() != incoming.data_ptr():
                    static.copy_(incoming, non_blocking=True)
            if captured.target.data_ptr() != target.data_ptr():
                captured.target.copy_(target, non_blocking=True)
            captured.graph.replay()
            torch.cuda.current_stream(captured.loss.device).synchronize()
            self._capsule.check_on_staged(tensors, destination_tokens)
            return {
                "tensors": tensors, "metadata": metadata,
                "outputs": {"loss": captured.loss.detach()},
                "executor": "cuda-graph-replay-v1",
            }
        if captured is None:
            result = self(tensors=tensors, metadata=metadata, inputs=inputs)
            result["executor"] = "cuda-graph-rejected-eager-v1"
            return result

        device = target.device
        torch.cuda.current_stream(device).synchronize()
        free_before, _total = torch.cuda.mem_get_info(device)
        reserved_before = torch.cuda.memory_reserved(device)
        static_inputs = tuple(value.clone() for value in model_inputs)
        static_target = target.clone()
        static_loss = torch.empty((), device=target.device, dtype=torch.float32)
        self._capsule.ensure_trainable_grads(tensors)
        gradients = tuple(
            tensors[name].grad for name in self._capsule.certificate.trainable_targets
        )
        try:
            copy_committed_state()
            self._capsule.compute_capturable_on_staged(
                tensors, static_inputs, static_target, static_loss=static_loss,
            )
            torch.cuda.current_stream(target.device).synchronize()
            eager_loss = static_loss.detach().to("cpu").clone()
            graph = torch.cuda.CUDAGraph()
            accepted = tuple(
                replay for replay in cache.values()
                if isinstance(replay, _CapturedReplay)
            )
            shared_pool = accepted[0].pool_id if accepted else None
            with torch.cuda.graph(graph, pool=shared_pool):
                copy_committed_state()
                self._capsule.compute_capturable_on_staged(
                    tensors, static_inputs, static_target, static_loss=static_loss,
                )
            torch.cuda.current_stream(target.device).synchronize()
            graph.replay()
            torch.cuda.current_stream(target.device).synchronize()
            captured_loss = static_loss.detach().to("cpu").clone()
            torch.testing.assert_close(captured_loss, eager_loss, rtol=1e-7, atol=1e-8)
            self._capsule.check_on_staged(tensors, destination_tokens)
            free_after, _total = torch.cuda.mem_get_info(device)
            reserved_after = torch.cuda.memory_reserved(device)
        except (RuntimeError, AssertionError):
            restore_staged()
            cache[slot_key] = None
            result = self(tensors=tensors, metadata=metadata, inputs=inputs)
            result["executor"] = "cuda-graph-rejected-eager-v1"
            return result
        except BaseException:
            restore_staged()
            raise
        finally:
            # Gradient storages are captured resources owned by the replay
            # descriptor, not unnamed process state hanging off root tensors.
            for name in self._capsule.certificate.trainable_targets:
                tensors[name].grad = None
        replay = _CapturedReplay(
            graph=graph, inputs=static_inputs, target=static_target,
            loss=static_loss, gradients=gradients,
            source_tokens=source_tokens,
            pool_id=tuple(int(value) for value in graph.pool()),
            non_allocator_bytes=max(
                0,
                int(free_before - free_after)
                - max(0, int(reserved_after - reserved_before)),
            ),
        )
        cache[slot_key] = replay
        return {
            "tensors": tensors, "metadata": metadata,
            "outputs": {"loss": static_loss.detach()},
            "executor": "cuda-graph-capture-v1",
        }


__all__ = [
    "CERTIFIED_TEXT_PREWRITE",
    "CUDA_GRAPH_EXECUTION",
    "DEFENSIVE_TEXT_SNAPSHOT",
    "EAGER_EXECUTION",
    "CapturedSelectiveProgram",
    "captured_selective_marker",
]
